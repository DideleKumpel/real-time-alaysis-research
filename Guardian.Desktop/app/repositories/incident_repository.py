from __future__ import annotations

import json
from datetime import datetime
from typing import Protocol

from app.models.incident import Incident, IncidentReason, IncidentStatus, UploadState
from app.repositories.database import Database
from app.utils.ids import new_id


class IncidentRepository(Protocol):
    def add(self, incident: Incident) -> Incident: ...
    def get(self, incident_id: int) -> Incident | None: ...
    def list(self, status: IncidentStatus | None = None, limit: int = 200) -> list[Incident]: ...
    def count(self, status: IncidentStatus | None = None) -> int: ...
    def update_status(self, incident_id: int, status: IncidentStatus) -> None: ...
    def update_note(self, incident_id: int, note: str | None) -> None: ...
    def delete(self, incident_id: int) -> None: ...
    def list_pending_upload(self, now: datetime, limit: int) -> list[Incident]: ...
    def count_pending_upload(self) -> int: ...
    def update_upload(self, incident: Incident) -> None: ...
    def queue_local_history(self) -> int: ...


class SqliteIncidentRepository:
    def __init__(self, database: Database):
        self.db = database

    @staticmethod
    def _from_row(row) -> Incident:
        return Incident(
            id=row["id"],
            camera_id=row["camera_id"],
            camera_name=row["camera_name"],
            reason=IncidentReason(row["reason"]),
            status=IncidentStatus(row["status"]),
            started_at=datetime.fromisoformat(row["started_at"]),
            ended_at=datetime.fromisoformat(row["ended_at"]),
            video_path=row["video_path"],
            thumbnail_path=row["thumbnail_path"],
            persons_count=row["persons_count"],
            recognized_names=json.loads(row["recognized_names"]),
            remote_id=row["remote_id"],
            upload_state=UploadState(row["upload_state"]),
            sync_attempts=row["sync_attempts"],
            last_sync_error=row["last_sync_error"],
            next_sync_at=datetime.fromisoformat(row["next_sync_at"]) if row["next_sync_at"] else None,
            note=row["note"],
        )

    def add(self, incident: Incident) -> Incident:
        cursor = self.db.execute(
            """INSERT INTO incidents (camera_id, camera_name, reason, status, started_at, ended_at, video_path,
                                      thumbnail_path, persons_count, recognized_names, remote_id, upload_state)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                incident.camera_id,
                incident.camera_name,
                incident.reason.value,
                incident.status.value,
                incident.started_at.isoformat(),
                incident.ended_at.isoformat(),
                incident.video_path,
                incident.thumbnail_path,
                incident.persons_count,
                json.dumps(incident.recognized_names, ensure_ascii=False),
                incident.remote_id,
                incident.upload_state.value,
            ),
        )
        incident.id = cursor.lastrowid
        return incident

    def get(self, incident_id: int) -> Incident | None:
        row = self.db.query_one("SELECT * FROM incidents WHERE id = ?", (incident_id,))
        return self._from_row(row) if row else None

    def list(self, status: IncidentStatus | None = None, limit: int = 200) -> list[Incident]:
        if status is None:
            rows = self.db.query("SELECT * FROM incidents ORDER BY started_at DESC LIMIT ?", (limit,))
        else:
            rows = self.db.query(
                "SELECT * FROM incidents WHERE status = ? ORDER BY started_at DESC LIMIT ?", (status.value, limit)
            )
        return [self._from_row(row) for row in rows]

    def count(self, status: IncidentStatus | None = None) -> int:
        if status is None:
            row = self.db.query_one("SELECT COUNT(*) FROM incidents")
        else:
            row = self.db.query_one("SELECT COUNT(*) FROM incidents WHERE status = ?", (status.value,))
        return int(row[0])

    def update_status(self, incident_id: int, status: IncidentStatus) -> None:
        self.db.execute("UPDATE incidents SET status = ? WHERE id = ?", (status.value, incident_id))

    def update_note(self, incident_id: int, note: str | None) -> None:
        self.db.execute("UPDATE incidents SET note = ? WHERE id = ?", (note, incident_id))

    def delete(self, incident_id: int) -> None:
        self.db.execute("DELETE FROM incidents WHERE id = ?", (incident_id,))

    # --- wysyłka do API ----------------------------------------------------------------

    _PENDING = "upload_state IN ('new', 'metadata', 'video')"

    def list_pending_upload(self, now: datetime, limit: int) -> list[Incident]:
        rows = self.db.query(
            f"""SELECT * FROM incidents WHERE {self._PENDING} AND (next_sync_at IS NULL OR next_sync_at <= ?)
                ORDER BY started_at LIMIT ?""",
            (now.isoformat(), limit),
        )
        return [self._from_row(row) for row in rows]

    def count_pending_upload(self) -> int:
        return int(self.db.query_one(f"SELECT COUNT(*) FROM incidents WHERE {self._PENDING}")[0])

    def update_upload(self, incident: Incident) -> None:
        self.db.execute(
            """UPDATE incidents SET remote_id = ?, upload_state = ?, sync_attempts = ?, last_sync_error = ?, next_sync_at = ?,
                                    synced = ? WHERE id = ?""",
            (
                incident.remote_id,
                incident.upload_state.value,
                incident.sync_attempts,
                incident.last_sync_error,
                incident.next_sync_at.isoformat() if incident.next_sync_at else None,
                int(incident.upload_state is UploadState.DONE),
                incident.id,
            ),
        )

    def queue_local_history(self) -> int:
        """Historia sprzed podłączenia API: nadaje identyfikatory i kolejkuje do wysyłki („wyślij historię”)."""
        rows = self.db.query("SELECT id FROM incidents WHERE upload_state = 'local'")
        self.db.transaction([
            ("UPDATE incidents SET remote_id = ?, upload_state = 'new' WHERE id = ?", (new_id(), row["id"])) for row in rows
        ])
        return len(rows)
