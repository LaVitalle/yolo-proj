from services.event_repository import save_event


def register_alert(label: str, confidence: float, image_path: str) -> int:
    return save_event(label, confidence, image_path)
