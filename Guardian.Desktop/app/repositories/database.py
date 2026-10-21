from __future__ import annotations

import shutil
import sqlite3
import threading
from pathlib import Path

from core.logger import get_logger

logger = get_logger(__name__)

SCHEMA_VERSION = 4

# Schemat v2 — punkt wyjścia; nowa baza powstaje jako v2 i przechodzi te same migracje co istniejące.
SCHEMA_V2 = """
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

# v3: API jest źródłem prawdy dla kont i twarzy; lokalna baza to cache + kolejka wysyłki.
MIGRATION_V3 = """
BEGIN;

-- persons: bez powiązania z lokalnym kontem (konta są w API), z powiązaniem z profilem twarzy w API.
-- Nazwa nie jest już unikalna — w API dwie osoby mogą mieć to samo imię.
CREATE TABLE persons_v3 (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    remote_id TEXT UNIQUE,
    kind TEXT NOT NULL DEFAULT 'family',
    remote_user_id TEXT,
    created_at TEXT NOT NULL
);
INSERT INTO persons_v3 (id, name, created_at) SELECT id, name, created_at FROM persons;
DROP TABLE persons;
ALTER TABLE persons_v3 RENAME TO persons;

ALTER TABLE face_samples ADD COLUMN remote_id TEXT;
ALTER TABLE face_samples ADD COLUMN status TEXT NOT NULL DEFAULT 'accepted';
ALTER TABLE face_samples ADD COLUMN rejection_reason TEXT;
ALTER TABLE face_samples ADD COLUMN synced INTEGER NOT NULL DEFAULT 0;
CREATE UNIQUE INDEX idx_face_samples_remote ON face_samples(remote_id);

-- incydenty: wieloetapowa wysyłka (metadane → nagranie → miniatura); kolumna synced zostaje dla zgodności
ALTER TABLE incidents ADD COLUMN remote_id TEXT;
ALTER TABLE incidents ADD COLUMN upload_state TEXT NOT NULL DEFAULT 'new';
ALTER TABLE incidents ADD COLUMN sync_attempts INTEGER NOT NULL DEFAULT 0;
ALTER TABLE incidents ADD COLUMN last_sync_error TEXT;
ALTER TABLE incidents ADD COLUMN next_sync_at TEXT;
UPDATE incidents SET upload_state = 'local';
CREATE UNIQUE INDEX idx_incidents_remote ON incidents(remote_id);
CREATE INDEX idx_incidents_upload ON incidents(upload_state);

-- kolejka drobnych zmian do wysłania (kamery, ustawienia, status incydentu, usunięcie zdjęcia)
CREATE TABLE outbox (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    payload TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    next_attempt_at TEXT NOT NULL,
    last_error TEXT,
    created_at TEXT NOT NULL
);

DROP TABLE users;

PRAGMA user_version = 3;
COMMIT;
"""


# v4: notatka do zdarzenia (jak w aplikacji mobilnej; wysyłana do API razem ze statusem).
MIGRATION_V4 = """
BEGIN;
ALTER TABLE incidents ADD COLUMN note TEXT;
PRAGMA user_version = 4;
COMMIT;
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

        has_data = bool(self._conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE type = 'table'").fetchone()[0])
        if has_data and self.path != ":memory:":
            backup = Path(f"{self.path}.v{version}.bak")
            if not backup.exists():
                shutil.copy2(self.path, backup)
                logger.info("Kopia bazy przed migracją: %s", backup)

        if version < 2:
            columns = [row[1] for row in self._conn.execute("PRAGMA table_info(face_samples)")]
            if "embedding" in columns:
                self._migrate_v1_face_samples()
            self._conn.executescript(SCHEMA_V2)
            self._conn.execute("PRAGMA user_version = 2")
            self._conn.commit()

        if version < 3:
            self._conn.executescript(MIGRATION_V3)
            if has_data:
                logger.info("Migracja bazy do v3: lokalne konta usunięte (konta są w API), dodano pola synchronizacji")

        self._conn.executescript(MIGRATION_V4)
        if has_data:
            logger.info("Migracja bazy do v4: notatki do zdarzeń")

    def _migrate_v1_face_samples(self) -> None:
        """v1 trzymała jeden embedding (Facenet) w face_samples — przenosimy go do face_embeddings."""
        rows = self._conn.execute("SELECT id, person_id, embedding, image_path, source, created_at FROM face_samples").fetchall()
        with self._conn:
            self._conn.execute("DROP TABLE face_samples")
            self._conn.executescript(SCHEMA_V2)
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

    def transaction(self, statements: list[tuple[str, tuple]]) -> None:
        """Kilka zapisów atomowo."""
        with self._lock, self._conn:
            for sql, params in statements:
                self._conn.execute(sql, params)

    def query(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def query_one(self, sql: str, params: tuple = ()) -> sqlite3.Row | None:
        with self._lock:
            return self._conn.execute(sql, params).fetchone()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
