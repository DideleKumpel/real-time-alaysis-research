from __future__ import annotations

from pathlib import Path

import cv2

from app.models.camera import Camera
from app.models.incident import Incident, IncidentStatus
from app.renderers.overlay import draw_analysis
from app.repositories.incident_repository import IncidentRepository
from app.services.event_tracker import EventSummary
from app.utils.image_utils import imwrite_unicode
from core.logger import get_logger

logger = get_logger(__name__)

THUMBNAIL_WIDTH = 480


class IncidentService:
    """Zapis i obsługa incydentów (nagranie + miniatura + metadane)."""

    def __init__(self, repository: IncidentRepository, thumbnails_dir: str | Path):
        self.repository = repository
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

    def set_status(self, incident_id: int, status: IncidentStatus) -> None:
        self.repository.update_status(incident_id, status)

    def delete_incident(self, incident_id: int) -> None:
        incident = self.repository.get(incident_id)
        if incident is None:
            return
        for path in (incident.video_path, incident.thumbnail_path):
            if path:
                Path(path).unlink(missing_ok=True)
        self.repository.delete(incident_id)
