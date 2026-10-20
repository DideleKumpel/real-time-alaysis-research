from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Protocol

from app.repositories.database import Database


@dataclass
class OutboxEntry:
    id: int
    kind: str
    payload: dict
    attempts: int
    next_attempt_at: datetime
    last_error: str | None
    created_at: datetime


class OutboxRepository(Protocol):
    def enqueue(self, kind: str, payload: dict, *, replace_pending: bool = False) -> None: ...
    def due(self, now: datetime, limit: int) -> list[OutboxEntry]: ...
    def complete(self, entry_id: int) -> None: ...
    def defer(self, entry_id: int, next_attempt_at: datetime, error: str | None, attempts: int) -> None: ...
    def count(self) -> int: ...


class SqliteOutboxRepository:
    """Kolejka drobnych zmian do wysłania do API, przetwarzana przez `SyncService`."""

    def __init__(self, database: Database, clock: Callable[[], datetime] = datetime.now):
        self.db = database
        self.clock = clock

    @staticmethod
    def _from_row(row) -> OutboxEntry:
        return OutboxEntry(
            id=row["id"],
            kind=row["kind"],
            payload=json.loads(row["payload"]),
            attempts=row["attempts"],
            next_attempt_at=datetime.fromisoformat(row["next_attempt_at"]),
            last_error=row["last_error"],
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    def enqueue(self, kind: str, payload: dict, *, replace_pending: bool = False) -> None:
        """`replace_pending`: dla stanów pełnych (lista kamer, ustawienia) liczy się tylko najnowszy wpis."""
        now = self.clock().isoformat()
        statements = []
        if replace_pending:
            statements.append(("DELETE FROM outbox WHERE kind = ?", (kind,)))
        statements.append((
            "INSERT INTO outbox (kind, payload, next_attempt_at, created_at) VALUES (?, ?, ?, ?)",
            (kind, json.dumps(payload, ensure_ascii=False), now, now),
        ))
        self.db.transaction(statements)

    def due(self, now: datetime, limit: int) -> list[OutboxEntry]:
        rows = self.db.query("SELECT * FROM outbox WHERE next_attempt_at <= ? ORDER BY id LIMIT ?", (now.isoformat(), limit))
        return [self._from_row(row) for row in rows]

    def complete(self, entry_id: int) -> None:
        self.db.execute("DELETE FROM outbox WHERE id = ?", (entry_id,))

    def defer(self, entry_id: int, next_attempt_at: datetime, error: str | None, attempts: int) -> None:
        self.db.execute(
            "UPDATE outbox SET next_attempt_at = ?, last_error = ?, attempts = ? WHERE id = ?",
            (next_attempt_at.isoformat(), error, attempts, entry_id),
        )

    def count(self) -> int:
        return int(self.db.query_one("SELECT COUNT(*) FROM outbox")[0])
