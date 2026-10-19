from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from app.models.camera import Camera
from core.logger import get_logger

logger = get_logger(__name__)


class CameraRepository(Protocol):
    def load(self) -> list[Camera]: ...
    def save(self, cameras: list[Camera]) -> None: ...


class JsonCameraRepository:
    """Rejestr kamer w pliku JSON (kamery są konfiguracją tego komputera)."""

    DEFAULT_CAMERAS = [Camera(id="cam-1", name="Kamera 1", source="0", source_type="index")]

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def load(self) -> list[Camera]:
        if not self.path.exists():
            cameras = list(self.DEFAULT_CAMERAS)
            self.save(cameras)
            return cameras

        try:
            with self.path.open("r", encoding="utf-8") as file:
                data = json.load(file)
            return [Camera.from_dict(item) for item in data]
        except (json.JSONDecodeError, OSError, KeyError, TypeError) as exc:
            logger.error("Nie udało się wczytać rejestru kamer %s: %s", self.path, exc)
            return []

    def save(self, cameras: list[Camera]) -> None:
        with self.path.open("w", encoding="utf-8") as file:
            json.dump([camera.to_dict() for camera in cameras], file, ensure_ascii=False, indent=2)
