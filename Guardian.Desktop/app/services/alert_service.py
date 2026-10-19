from __future__ import annotations

import queue

from app.models.incident import Incident
from core.logger import get_logger

logger = get_logger(__name__)


class AlertService:
    """Powiadamianie o nowych incydentach.

    W wersji bez API alerty trafiają do kolejki odczytywanej przez UI (powiadomienie
    w oknie). W etapie API tutaj dojdzie wysyłka do serwera, który roześle push na telefony.
    `publish()` jest wołane z wątków kamer, `drain()` z wątku UI.
    """

    def __init__(self):
        self._queue: queue.Queue[Incident] = queue.Queue()

    def publish(self, incident: Incident) -> None:
        logger.warning("ALERT: %s — kamera %s (incydent #%s)", incident.reason.label, incident.camera_name, incident.id)
        self._queue.put(incident)

    def drain(self) -> list[Incident]:
        incidents = []
        while True:
            try:
                incidents.append(self._queue.get_nowait())
            except queue.Empty:
                return incidents
