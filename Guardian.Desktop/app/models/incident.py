from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum


class IncidentReason(str, Enum):
    UNKNOWN_FACE = "unknown_face"
    NO_FACE = "no_face"

    @property
    def label(self) -> str:
        return {"unknown_face": "Obca osoba", "no_face": "Osoba bez widocznej twarzy"}[self.value]


class IncidentStatus(str, Enum):
    NEW = "new"
    CONFIRMED = "confirmed"
    FALSE_ALARM = "false_alarm"

    @property
    def label(self) -> str:
        return {"new": "Nowy", "confirmed": "Potwierdzony", "false_alarm": "Fałszywy alarm"}[self.value]


@dataclass
class Incident:
    id: int | None
    camera_id: str
    camera_name: str
    reason: IncidentReason
    started_at: datetime
    ended_at: datetime
    video_path: str | None = None
    thumbnail_path: str | None = None
    status: IncidentStatus = IncidentStatus.NEW
    persons_count: int = 0
    recognized_names: list[str] = field(default_factory=list)
    synced: bool = False  # czy wysłano do serwera (etap API)

    @property
    def duration_seconds(self) -> float:
        return max(0.0, (self.ended_at - self.started_at).total_seconds())
