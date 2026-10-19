from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

from core.logger import get_logger

logger = get_logger(__name__)

SCHEMA_VERSION = 2

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    login TEXT NOT NULL UNIQUE COLLATE NOCASE,
    email TEXT NOT NULL,
    first_name TEXT NOT NULL,
    last_name TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS persons (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
    created_at TEXT NOT NULL
);

-- zdjęcie twarzy (wycinek z kamery lub pliku)
CREATE TABLE IF NOT EXISTS face_samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id INTEGER NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
    image_path TEXT,
    source TEXT NOT NULL,
    created_at TEXT NOT NULL
);

-- embeddingi zdjęcia: osobno dla każdego modelu i wariantu augmentacji
CREATE TABLE IF NOT EXISTS face_embeddings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sample_id INTEGER NOT NULL REFERENCES face_samples(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    variant TEXT NOT NULL,
    embedding BLOB NOT NULL,
    UNIQUE (sample_id, model, variant)
);

CREATE TABLE IF NOT EXISTS incidents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    camera_id TEXT NOT NULL,
    camera_name TEXT NOT NULL,
    reason TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT NOT NULL,
    video_path TEXT,
    thumbnail_path TEXT,
    persons_count INTEGER NOT NULL DEFAULT 0,
    recognized_names TEXT NOT NULL DEFAULT '[]',
    synced INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_incidents_started_at ON incidents(started_at DESC);
CREATE INDEX IF NOT EXISTS idx_face_samples_person ON face_samples(person_id);
CREATE INDEX IF NOT EXISTS idx_face_embeddings_model ON face_embeddings(model, variant);
"""


class Database:
    """Lokalna baza SQLite — jedno połączenie współdzielone przez wątki (z blokadą)."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._migrate()
        self._conn.execute("PRAGMA foreign_keys = ON")

    def _migrate(self) -> None:
        version = self._conn.execute("PRAGMA user_version").fetchone()[0]
        if version >= SCHEMA_VERSION:
            return

        columns = [row[1] for row in self._conn.execute("PRAGMA table_info(face_samples)")]
        if "embedding" in columns:
            self._migrate_v1_face_samples()
        self._conn.executescript(SCHEMA)
        self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        self._conn.commit()

    def _migrate_v1_face_samples(self) -> None:
        """v1 trzymała jeden embedding (Facenet) w face_samples — przenosimy go do face_embeddings."""
        rows = self._conn.execute("SELECT id, person_id, embedding, image_path, source, created_at FROM face_samples").fetchall()
        with self._conn:
            self._conn.execute("DROP TABLE face_samples")
            self._conn.executescript(SCHEMA)
            for row in rows:
                self._conn.execute(
                    "INSERT INTO face_samples (id, person_id, image_path, source, created_at) VALUES (?, ?, ?, ?, ?)",
                    (row["id"], row["person_id"], row["image_path"], row["source"], row["created_at"]),
                )
                self._conn.execute(
                    "INSERT INTO face_embeddings (sample_id, model, variant, embedding) VALUES (?, 'Facenet', 'original', ?)",
                    (row["id"], row["embedding"]),
                )
        logger.info("Migracja bazy: przeniesiono %d embeddingów twarzy do tabeli face_embeddings", len(rows))

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            cursor = self._conn.execute(sql, params)
            self._conn.commit()
            return cursor

    def executemany(self, sql: str, rows: list[tuple]) -> None:
        with self._lock:
            self._conn.executemany(sql, rows)
            self._conn.commit()

    def query(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def query_one(self, sql: str, params: tuple = ()) -> sqlite3.Row | None:
        with self._lock:
            return self._conn.execute(sql, params).fetchone()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
