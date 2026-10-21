from __future__ import annotations

from pathlib import Path

import cv2

from app.models.camera import Camera
from app.models.incident import Incident, IncidentStatus, UploadState
from app.renderers.overlay import draw_analysis
from app.repositories.incident_repository import IncidentRepository
from app.repositories.outbox_repository import OutboxRepository
from app.services.event_tracker import EventSummary
from app.utils.ids import new_id
from app.utils.image_utils import imwrite_unicode
from core.logger import get_logger

logger = get_logger(__name__)

THUMBNAIL_WIDTH = 480
OUTBOX_INCIDENT_STATUS = "incident_status"
OUTBOX_INCIDENT_DELETE = "incident_delete"


NOTE_MAX_LENGTH = 1000  # jak w API (UpdateIncidentStatusRequest.Note)


def normalize_note(note: str | None) -> str | None:
    """Pusta notatka = brak notatki; dłuższa niż limit API jest przycinana."""
    text = (note or "").strip()
    return text[:NOTE_MAX_LENGTH] or None


def review_payload(incident: Incident) -> dict:
    """Wpis kolejki: status i notatka (pusty napis usuwa notatkę w API)."""
    return {"incidentId": incident.remote_id, "status": incident.status.api_value, "note": incident.note or ""}


class IncidentService:
    """Zapis i obsługa incydentów (nagranie + miniatura + metadane).

    Incydent jest zawsze najpierw zapisywany lokalnie (także bez połączenia z API), z identyfikatorem
    UUID v7 nadanym od razu; do API wysyła go w tle `SyncService`. Zmiany statusu i usunięcia trafiają
    do kolejki wysyłki (outbox).
    """

    def __init__(self, repository: IncidentRepository, thumbnails_dir: str | Path, outbox: OutboxRepository | None = None):
        self.repository = repository
        self.outbox = outbox
        self.thumbnails_dir = Path(thumbnails_dir)
        self.thumbnails_dir.mkdir(parents=True, exist_ok=True)

    def create_from_event(self, camera: Camera, summary: EventSummary, video_path: Path | None) -> Incident:
        stem = video_path.stem if video_path else f"{camera.id}_{summary.started_at:%Y%m%d_%H%M%S}"
        thumbnail_path = self._save_thumbnail(stem, summary)

        incident = Incident(
            id=None,
            camera_id=camera.id,
            camera_name=camera.name,
            reason=summary.reason,
            started_at=summary.started_at,
            ended_at=summary.ended_at,
            video_path=str(video_path) if video_path else None,
            thumbnail_path=str(thumbnail_path) if thumbnail_path else None,
            persons_count=summary.persons_count,
            recognized_names=summary.recognized_names,
            remote_id=new_id(),
            upload_state=UploadState.NEW,
        )
        incident = self.repository.add(incident)
        logger.info("Zapisano incydent #%s: %s, kamera %s", incident.id, incident.reason.value, camera.id)
        return incident

    def _save_thumbnail(self, stem: str, summary: EventSummary) -> Path | None:
        if summary.snapshot is None:
            return None

        image = draw_analysis(summary.snapshot, summary.snapshot_analysis)
        height, width = image.shape[:2]
        if width > THUMBNAIL_WIDTH:
            image = cv2.resize(image, (THUMBNAIL_WIDTH, int(height * THUMBNAIL_WIDTH / width)), interpolation=cv2.INTER_AREA)

        path = self.thumbnails_dir / f"{stem}.jpg"
        if not imwrite_unicode(path, image):
            logger.warning("Nie udało się zapisać miniatury %s", path)
            return None
        return path

    def list_incidents(self, status: IncidentStatus | None = None, limit: int = 200) -> list[Incident]:
        return self.repository.list(status, limit)

    def get(self, incident_id: int) -> Incident | None:
        return self.repository.get(incident_id)

    def count(self, status: IncidentStatus | None = None) -> int:
        return self.repository.count(status)

    def pending_upload_count(self) -> int:
        return self.repository.count_pending_upload()

    def set_status(self, incident_id: int, status: IncidentStatus, note: str | None = None) -> Incident | None:
        """Zmiana statusu; `note` (gdy podana) zapisuje też notatkę — tak jak w aplikacji mobilnej."""
        incident = self.repository.get(incident_id)
        if incident is None:
            return None
        self.repository.update_status(incident_id, status)
        incident.status = status
        if note is not None:
            incident.note = normalize_note(note)
            self.repository.update_note(incident_id, incident.note)
        self._send_review(incident)
        return incident

    def save_note(self, incident_id: int, note: str) -> Incident | None:
        """Sama notatka, bez zmiany statusu. API przyjmuje notatkę razem ze statusem, więc wysyłamy obecny status."""
        incident = self.repository.get(incident_id)
        if incident is None:
            return None
        incident.note = normalize_note(note)
        self.repository.update_note(incident_id, incident.note)
        self._send_review(incident)
        return incident

    def _send_review(self, incident: Incident) -> None:
        if self._known_remotely(incident):
            self.outbox.enqueue(OUTBOX_INCIDENT_STATUS, review_payload(incident))

    def delete_incident(self, incident_id: int) -> None:
        incident = self.repository.get(incident_id)
        if incident is None:
            return
        for path in (incident.video_path, incident.thumbnail_path):
            if path:
                Path(path).unlink(missing_ok=True)
        self.repository.delete(incident_id)
        if self._known_remotely(incident):
            self.outbox.enqueue(OUTBOX_INCIDENT_DELETE, {"incidentId": incident.remote_id})

    def _known_remotely(self, incident: Incident) -> bool:
        """Incydent mógł już trafić do API (wysłane metadane). Niewysłany zmienia się tylko lokalnie."""
        return (self.outbox is not None and incident.remote_id is not None
                and incident.upload_state not in (UploadState.LOCAL, UploadState.NEW))
