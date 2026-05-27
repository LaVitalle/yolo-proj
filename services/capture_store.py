from pathlib import Path

from services.config import settings


def list_recent_captures(limit: int = 12) -> list[str]:
    save_dir = Path(settings.save_dir)
    if not save_dir.exists():
        return []

    files = [path for path in save_dir.iterdir() if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    files.sort(key=lambda path: path.stat().st_mtime, reverse=True)

    return [f"/static/captures/{file.name}" for file in files[:limit]]
