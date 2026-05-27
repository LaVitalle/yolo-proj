import os
import threading
import time
from collections import defaultdict
from datetime import datetime
from typing import Iterator

import cv2
from ultralytics import YOLO

from services.config import settings
from services.event_repository import save_event


class VideoMonitor:
    def __init__(self) -> None:
        os.makedirs(settings.save_dir, exist_ok=True)

        self._model = YOLO(settings.model_path)
        self._frame_lock = threading.Lock()
        self._last_frame = None
        self._last_frame_time: float = 0.0
        self._is_connected: bool = False
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._detection_state: dict[str, int] = defaultdict(int)
        self._last_alert_time: dict[str, float] = defaultdict(lambda: 0.0)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()

    @property
    def is_connected(self) -> bool:
        return self._is_connected

    @property
    def has_live_frame(self) -> bool:
        with self._frame_lock:
            return self._last_frame is not None

    def status(self) -> dict:
        return {
            "online": self._is_connected and self.has_live_frame,
            "connected": self._is_connected,
            "has_live_frame": self.has_live_frame,
            "source": str(settings.camera_source),
            "source_type": settings.source_type(),
            "last_frame_at": (
                datetime.fromtimestamp(self._last_frame_time).strftime("%Y-%m-%d %H:%M:%S")
                if self._last_frame_time
                else None
            ),
        }

    def get_jpeg_frame(self) -> bytes | None:
        with self._frame_lock:
            frame = None if self._last_frame is None else self._last_frame.copy()

        if frame is None:
            return None

        success, buffer = cv2.imencode(".jpg", frame)
        if not success:
            return None
        return buffer.tobytes()

    def mjpeg_stream(self) -> Iterator[bytes]:
        boundary = b"--frame"
        while not self._stop_event.is_set():
            jpeg = self.get_jpeg_frame()
            if jpeg is None:
                time.sleep(0.1)
                continue

            yield boundary + b"\r\n"
            yield b"Content-Type: image/jpeg\r\n"
            yield f"Content-Length: {len(jpeg)}\r\n\r\n".encode()
            yield jpeg
            yield b"\r\n"
            time.sleep(0.05)

    def _open_capture(self) -> cv2.VideoCapture | None:
        cap = cv2.VideoCapture(settings.camera_source)
        if not cap.isOpened():
            cap.release()
            return None
        return cap

    def _run(self) -> None:
        while not self._stop_event.is_set():
            cap = self._open_capture()
            if cap is None:
                self._is_connected = False
                print(
                    f"[video_monitor] Falha ao abrir camera ({settings.camera_source}). "
                    f"Nova tentativa em {settings.camera_reconnect_seconds}s."
                )
                time.sleep(settings.camera_reconnect_seconds)
                continue

            self._is_connected = True
            print(f"[video_monitor] Camera conectada: {settings.camera_source}")

            try:
                self._capture_loop(cap)
            except Exception as exc:
                print(f"[video_monitor] Erro no loop de captura: {exc}")
            finally:
                cap.release()
                self._is_connected = False

            if not self._stop_event.is_set():
                print(f"[video_monitor] Stream caiu. Reconectando em {settings.camera_reconnect_seconds}s.")
                time.sleep(settings.camera_reconnect_seconds)

    def _capture_loop(self, cap: cv2.VideoCapture) -> None:
        consecutive_failures = 0

        while not self._stop_event.is_set():
            ok, frame = cap.read()
            if not ok or frame is None:
                consecutive_failures += 1
                if consecutive_failures > 30:
                    return
                time.sleep(0.2)
                continue

            consecutive_failures = 0
            results = self._model(frame, conf=settings.confidence_threshold, verbose=False)
            self._process_results(frame, results)

            with self._frame_lock:
                self._last_frame = frame
                self._last_frame_time = time.time()

            time.sleep(0.05)

    def _process_results(self, frame, results) -> None:
        found_labels: set[str] = set()
        best_conf: dict[str, float] = {}

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for box in boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                label = self._model.names[cls_id]

                if label not in settings.target_classes:
                    continue

                found_labels.add(label)
                if label not in best_conf or conf > best_conf[label]:
                    best_conf[label] = conf

                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                self._draw_box(frame, x1, y1, x2, y2, label, conf)

        for label in settings.target_classes:
            if label in found_labels:
                self._detection_state[label] += 1
            else:
                self._detection_state[label] = 0

        for label in found_labels:
            if (
                self._detection_state[label] >= settings.min_consecutive_frames
                and self._should_alert(label)
            ):
                self._persist_alert(frame, label, best_conf.get(label, 0.0))

    def _draw_box(self, frame, x1: int, y1: int, x2: int, y2: int, label: str, conf: float) -> None:
        text = f"{label} {conf:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            frame,
            text,
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

    def _should_alert(self, label: str) -> bool:
        now = time.time()
        return (now - self._last_alert_time[label]) > settings.alert_cooldown_seconds

    def _persist_alert(self, frame, label: str, confidence: float) -> None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{timestamp}_{label}.jpg"
        filepath = os.path.join(settings.save_dir, filename)

        cv2.imwrite(filepath, frame)
        image_path = f"/static/captures/{filename}"

        event_id = save_event(label, confidence, image_path)
        self._last_alert_time[label] = time.time()
        print(f"[video_monitor] Alerta #{event_id}: {label} ({confidence:.2f}) -> {filepath}")


video_monitor = VideoMonitor()
