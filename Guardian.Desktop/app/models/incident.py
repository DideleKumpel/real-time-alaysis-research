from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum


class IncidentReason(str, Enum):
    UNKNOWN_FACE = "unknown_face"
    NO_FACE = "no_face"

    @property
    def label(self) -> str:
        return {"unknown_face": "Obca osoba", "no_face": "Osoba bez widocznej twarzy"}[self.value]

    @property
    def api_value(self) -> str:
        return {"unknown_face": "UnknownFace", "no_face": "NoFace"}[self.value]


class IncidentStatus(str, Enum):
    NEW = "new"
    CONFIRMED = "confirmed"
    FALSE_ALARM = "false_alarm"

    @property
    def label(self) -> str:
        return {"new": "Nowy", "confirmed": "Potwierdzony", "false_alarm": "Fałszywy alarm"}[self.value]

    @property
    def api_value(self) -> str:
        return {"new": "New", "confirmed": "Confirmed", "false_alarm": "FalseAlarm"}[self.value]


class UploadState(str, Enum):
    """Etapy wysyłki incydentu do API (każdy idempotentny, stan zapisywany po sukcesie)."""

    LOCAL = "local"        # historia sprzed podłączenia API — wysyłana tylko na życzenie (kreator)
    NEW = "new"            # czeka na wysłanie metadanych
    METADATA = "metadata"  # metadane wysłane, czeka nagranie
    VIDEO = "video"        # nagranie wysłane, czeka miniatura
    DONE = "done"

    @property
    def is_pending(self) -> bool:
        return self in (UploadState.NEW, UploadState.METADATA, UploadState.VIDEO)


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
    remote_id: str | None = None        # UUID v7 nadany przy zapisie (idempotentna wysyłka)
    upload_state: UploadState = UploadState.NEW
    sync_attempts: int = 0
    last_sync_error: str | None = None
    next_sync_at: datetime | None = None
    note: str | None = None               # notatka do oceny zdarzenia (np. „kurier”), max 1000 znaków jak w API

    @property
    def duration_seconds(self) -> float:
        return max(0.0, (self.ended_at - self.started_at).total_seconds())
