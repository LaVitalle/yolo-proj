import sqlite3
from datetime import datetime
from typing import Any

from services.config import settings


def _connect() -> sqlite3.Connection:
    return sqlite3.connect(settings.db_path)


def init_db() -> None:
    conn = _connect()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_time TEXT NOT NULL,
                label TEXT NOT NULL,
                confidence REAL NOT NULL,
                image_path TEXT
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


def save_event(label: str, confidence: float, image_path: str) -> int:
    conn = _connect()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO events (event_time, label, confidence, image_path)
            VALUES (?, ?, ?, ?)
            """,
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                label,
                float(confidence),
                image_path,
            ),
        )
        conn.commit()
        return cur.lastrowid or 0
    finally:
        conn.close()


def list_events(limit: int = 50) -> list[dict[str, Any]]:
    conn = _connect()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT id, event_time, label, confidence, image_path
            FROM events
            ORDER BY id DESC
            LIMIT ?
            """,
            (int(limit),),
        )
        rows = cur.fetchall()
    finally:
        conn.close()

    return [
        {
            "id": row[0],
            "event_time": row[1],
            "label": row[2],
            "confidence": row[3],
            "image_path": row[4],
        }
        for row in rows
    ]


def count_events() -> int:
    conn = _connect()
    try:
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM events")
        row = cur.fetchone()
        return int(row[0]) if row else 0
    finally:
        conn.close()
