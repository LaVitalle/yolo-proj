import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _get_str(name: str, default: str) -> str:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw


def _parse_camera_source(raw: str) -> int | str:
    stripped = raw.strip()
    if stripped.isdigit():
        return int(stripped)
    return stripped


@dataclass(frozen=True)
class Settings:
    ollama_url: str = field(default_factory=lambda: _get_str("OLLAMA_URL", "http://127.0.0.1:11434/api/chat"))
    ollama_model: str = field(default_factory=lambda: _get_str("OLLAMA_MODEL", "llama3"))
    ollama_timeout: int = field(default_factory=lambda: _get_int("OLLAMA_TIMEOUT", 120))
    ollama_keep_alive: str = field(default_factory=lambda: _get_str("OLLAMA_KEEP_ALIVE", "30m"))
    ollama_temperature: float = field(default_factory=lambda: _get_float("OLLAMA_TEMPERATURE", 0.3))
    ollama_num_predict: int = field(default_factory=lambda: _get_int("OLLAMA_NUM_PREDICT", 512))

    agent_event_limit: int = field(default_factory=lambda: _get_int("AGENT_EVENT_LIMIT", 12))

    camera_source: int | str = field(
        default_factory=lambda: _parse_camera_source(
            _get_str(
                "CAMERA_SOURCE",
                "https://wzmedia.dot.ca.gov/D11/C214_SB_5_at_Via_De_San_Ysidro.stream/playlist.m3u8",
            )
        )
    )
    camera_reconnect_seconds: int = field(default_factory=lambda: _get_int("CAMERA_RECONNECT_SECONDS", 5))
    confidence_threshold: float = field(default_factory=lambda: _get_float("CONFIDENCE_THRESHOLD", 0.45))
    min_consecutive_frames: int = field(default_factory=lambda: _get_int("MIN_CONSECUTIVE_FRAMES", 3))
    alert_cooldown_seconds: int = field(default_factory=lambda: _get_int("ALERT_COOLDOWN_SECONDS", 20))

    target_classes: frozenset[str] = field(
        default_factory=lambda: frozenset({"person", "car", "motorcycle", "truck", "bus"})
    )

    weather_latitude: float = field(default_factory=lambda: _get_float("WEATHER_LATITUDE", 32.5533))
    weather_longitude: float = field(default_factory=lambda: _get_float("WEATHER_LONGITUDE", -117.0539))

    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    db_path: str = field(default_factory=lambda: str(Path(__file__).resolve().parent.parent / "detections.db"))
    save_dir: str = field(default_factory=lambda: str(Path(__file__).resolve().parent.parent / "static" / "captures"))
    model_path: str = field(default_factory=lambda: str(Path(__file__).resolve().parent.parent / "yolov8n.pt"))

    def source_type(self) -> str:
        if isinstance(self.camera_source, int):
            return "webcam"
        lowered = self.camera_source.lower()
        if lowered.startswith(("http://", "https://", "rtsp://", "rtmp://")):
            return "stream"
        return "file"


settings = Settings()
