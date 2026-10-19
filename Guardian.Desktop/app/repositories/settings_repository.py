from __future__ import annotations

import json
from dataclasses import asdict, fields
from pathlib import Path
from typing import Protocol

from app.models.app_settings import AiSettings
from core.logger import get_logger

logger = get_logger(__name__)


class SettingsRepository(Protocol):
    def load(self, defaults: AiSettings) -> AiSettings: ...
    def save(self, settings: AiSettings) -> None: ...


class JsonSettingsRepository:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def load(self, defaults: AiSettings) -> AiSettings:
        if not self.path.exists():
            return defaults
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.error("Nie udało się wczytać ustawień %s: %s", self.path, exc)
            return defaults
        known = {field.name for field in fields(AiSettings)}
        return AiSettings(**{**asdict(defaults), **{k: v for k, v in data.items() if k in known}})

    def save(self, settings: AiSettings) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(asdict(settings), ensure_ascii=False, indent=2), encoding="utf-8")
