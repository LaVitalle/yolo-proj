from dataclasses import dataclass

from ultralytics import YOLO

from services.config import settings


@dataclass
class Detection:
    label: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int


class DetectionService:
    def __init__(self) -> None:
        self._model = YOLO(settings.model_path)

    def detect(self, frame) -> list[Detection]:
        results = self._model(frame, conf=settings.confidence_threshold, verbose=False)
        detections: list[Detection] = []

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

                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                detections.append(Detection(
                    label=label,
                    confidence=conf,
                    x1=x1, y1=y1, x2=x2, y2=y2,
                ))

        return detections


detection_service = DetectionService()
