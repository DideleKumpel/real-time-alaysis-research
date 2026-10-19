from __future__ import annotations

import json
from datetime import datetime
from typing import Protocol

from app.models.incident import Incident, IncidentReason, IncidentStatus
from app.repositories.database import Database


class IncidentRepository(Protocol):
    def add(self, incident: Incident) -> Incident: ...
    def get(self, incident_id: int) -> Incident | None: ...
    def list(self, status: IncidentStatus | None = None, limit: int = 200) -> list[Incident]: ...
    def count(self, status: IncidentStatus | None = None) -> int: ...
    def update_status(self, incident_id: int, status: IncidentStatus) -> None: ...
    def delete(self, incident_id: int) -> None: ...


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
            synced=bool(row["synced"]),
        )

    def add(self, incident: Incident) -> Incident:
        cursor = self.db.execute(
            """INSERT INTO incidents (camera_id, camera_name, reason, status, started_at, ended_at,
                                      video_path, thumbnail_path, persons_count, recognized_names, synced)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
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
                int(incident.synced),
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

    def delete(self, incident_id: int) -> None:
        self.db.execute("DELETE FROM incidents WHERE id = ?", (incident_id,))
