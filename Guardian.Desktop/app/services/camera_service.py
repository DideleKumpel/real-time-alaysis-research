from __future__ import annotations

import re
import threading
from typing import Callable

from app.models.camera import Camera
from app.repositories.camera_repository import CameraRepository


class CameraService:
    """Rejestr kamer podłączonych do komputera.

    Serwis nie otwiera kamer — stan połączenia na żywo raportuje `MonitoringService`
    (otwieranie tej samej kamery drugi raz blokowałoby wątek monitoringu).
    """

    def __init__(self, repository: CameraRepository, on_change: Callable[[list[Camera]], None] | None = None):
        self.repository = repository
        self.on_change = on_change  # np. kolejkowanie wysyłki listy kamer do API
        self._lock = threading.Lock()
        self._cameras = repository.load()

    def list_cameras(self) -> list[Camera]:
        with self._lock:
            return list(self._cameras)

    def get(self, camera_id: str) -> Camera | None:
        with self._lock:
            return next((camera for camera in self._cameras if camera.id == camera_id), None)

    def add_camera(self, name: str, source: str, source_type: str = "index") -> Camera:
        name = (name or "").strip()
        source = (source or "").strip()
        source_type = "index" if source_type in ("index", "camera_index") else "url"

        if not name or not source:
            raise ValueError("Nazwa i źródło kamery są wymagane.")
        if source_type == "index" and not (source.isdigit() and int(source) >= 0):
            raise ValueError("Dla kamery USB wpisz numer indeksu, np. 0, 1, 2.")

        with self._lock:
            if any(camera.source == source and camera.source_type == source_type for camera in self._cameras):
                raise ValueError("Kamera z tym źródłem jest już dodana.")
            camera = Camera(id=self._next_id(), name=name, source=source, source_type=source_type)
            self._cameras.append(camera)
            self.repository.save(self._cameras)
        self._notify()
        return camera

    def remove_camera(self, camera_id: str) -> bool:
        with self._lock:
            before = len(self._cameras)
            self._cameras = [camera for camera in self._cameras if camera.id != camera_id]
            removed = len(self._cameras) < before
            if removed:
                self.repository.save(self._cameras)
        if removed:
            self._notify()
        return removed

    def _notify(self) -> None:
        if self.on_change is not None:
            self.on_change(self.list_cameras())

    def _next_id(self) -> str:
        numbers = [int(m.group(1)) for c in self._cameras if (m := re.fullmatch(r"cam-(\d+)", c.id))]
        return f"cam-{max(numbers, default=0) + 1}"
