from __future__ import annotations

import shutil
import sqlite3
import threading
from pathlib import Path

from core.logger import get_logger

logger = get_logger(__name__)

SCHEMA_VERSION = 5

# Aktualny schemat — nowa baza powstaje od razu w tej wersji.
SCHEMA = """
CREATE TABLE persons (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    remote_id TEXT UNIQUE,
    kind TEXT NOT NULL DEFAULT 'family',
    remote_user_id TEXT,
    created_at TEXT NOT NULL
);

-- zdjęcie twarzy (wycinek z kamery, pliku albo z API)
CREATE TABLE face_samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id INTEGER NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
    image_path TEXT,
    source TEXT NOT NULL,
    created_at TEXT NOT NULL,
    remote_id TEXT,
    status TEXT NOT NULL DEFAULT 'accepted',
    rejection_reason TEXT,
    synced INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX idx_face_samples_person ON face_samples(person_id);
CREATE UNIQUE INDEX idx_face_samples_remote ON face_samples(remote_id);

-- embeddingi zdjęcia (model SFace — app/config/settings.py: FACE_MODEL), osobno dla każdego wariantu augmentacji
CREATE TABLE face_embeddings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sample_id INTEGER NOT NULL REFERENCES face_samples(id) ON DELETE CASCADE,
    variant TEXT NOT NULL,
    embedding BLOB NOT NULL,
    UNIQUE (sample_id, variant)
);

CREATE TABLE incidents (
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
    synced INTEGER NOT NULL DEFAULT 0,
    remote_id TEXT,
    upload_state TEXT NOT NULL DEFAULT 'new',
    sync_attempts INTEGER NOT NULL DEFAULT 0,
    last_sync_error TEXT,
    next_sync_at TEXT,
    note TEXT
);
CREATE INDEX idx_incidents_started_at ON incidents(started_at DESC);
CREATE UNIQUE INDEX idx_incidents_remote ON incidents(remote_id);
CREATE INDEX idx_incidents_upload ON incidents(upload_state);

-- kolejka drobnych zmian do wysłania do API (kamery, ustawienia, status incydentu, usunięcie zdjęcia)
CREATE TABLE outbox (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    payload TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    next_attempt_at TEXT NOT NULL,
    last_error TEXT,
    created_at TEXT NOT NULL
);
"""

# v5: jeden model twarzy (SFace) — kolumna `model` znika, embeddingi innych modeli są usuwane.
# Brakujące embeddingi SFace FaceService.ensure_embeddings liczy ze zdjęć przy starcie monitoringu.
MIGRATION_V5 = """
BEGIN;
CREATE TABLE face_embeddings_v5 (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sample_id INTEGER NOT NULL REFERENCES face_samples(id) ON DELETE CASCADE,
    variant TEXT NOT NULL,
    embedding BLOB NOT NULL,
    UNIQUE (sample_id, variant)
);
INSERT INTO face_embeddings_v5 (sample_id, variant, embedding)
    SELECT sample_id, variant, embedding FROM face_embeddings WHERE model = 'SFace';
DROP INDEX IF EXISTS idx_face_embeddings_model;
DROP TABLE face_embeddings;
ALTER TABLE face_embeddings_v5 RENAME TO face_embeddings;
PRAGMA user_version = 5;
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
        has_tables = bool(self._conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE type = 'table'").fetchone()[0])
        if not has_tables:
            self._conn.executescript(SCHEMA + f"PRAGMA user_version = {SCHEMA_VERSION};")
            return
        if version < 4:
            raise RuntimeError(f"Baza {self.path} ma wersję v{version}, która nie jest już obsługiwana — "
                               "usuń plik bazy (zostanie utworzona od nowa i zsynchronizowana z API).")

        if self.path != ":memory:":
            backup = Path(f"{self.path}.v{version}.bak")
            if not backup.exists():
                shutil.copy2(self.path, backup)
                logger.info("Kopia bazy przed migracją: %s", backup)
        removed = self._conn.execute("SELECT COUNT(*) FROM face_embeddings WHERE model <> 'SFace'").fetchone()[0]
        self._conn.executescript(MIGRATION_V5)
        logger.info("Migracja bazy do v5: tylko model SFace, usunięto %d embeddingów innych modeli", removed)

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
