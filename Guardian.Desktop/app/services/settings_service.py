from __future__ import annotations

import csv
import re
from dataclasses import replace
from pathlib import Path
from typing import Callable

from app.config import settings as config
from app.config.sensitivity import SensitivityProfile, get_profile
from app.models.app_settings import AiSettings, YoloModelOption
from app.repositories.settings_repository import SettingsRepository
from core.logger import get_logger

logger = get_logger(__name__)


def _normalize_model_name(name: str) -> str:
    """'YOLOv11m' / 'yolo11m_V1_...' → 'yolo11m' (do łączenia z tabelą porównawczą)."""
    match = re.match(r"yolo[v]?(\d+[a-z])", name.lower())
    return f"yolo{match.group(1)}" if match else name.lower()


def _load_comparison(csv_path: Path) -> dict[str, str]:
    """Krótki opis metryk z tabeli porównawczej z części badawczej (jeśli istnieje)."""
    if not csv_path.exists():
        return {}
    summary = {}
    try:
        with csv_path.open(encoding="utf-8") as file:
            for row in csv.DictReader(file):
                summary[_normalize_model_name(row["Model"])] = (
                    f"mAP@0.5 {float(row['mAP@0.5']):.3f} · CPU {float(row['FPS_CPU']):.0f} FPS"
                )
    except (OSError, KeyError, ValueError) as exc:
        logger.warning("Nie udało się wczytać %s: %s", csv_path, exc)
    return summary


def discover_yolo_models() -> list[YoloModelOption]:
    """Modele w Guardian.Desktop/models oraz wytrenowane w części badawczej (models/YOLO/*/weights/best.pt)."""
    options = [
        YoloModelOption(id=path.name, label=f"{path.name} (wbudowany)", path=str(path))
        for path in sorted(config.MODELS_DIR.glob("*.pt"))
    ]
    comparison = _load_comparison(config.YOLO_COMPARISON_CSV)
    if config.TRAINED_YOLO_DIR.exists():
        for weights in sorted(config.TRAINED_YOLO_DIR.glob("*/weights/best.pt")):
            run = weights.parent.parent.name
            metrics = comparison.get(_normalize_model_name(run))
            options.append(YoloModelOption(id=run, label=f"{run}" + (f" — {metrics}" if metrics else ""), path=str(weights)))
    return options


class SettingsService:
    """Bieżące ustawienia AI (czułość, modele YOLO, augmentacja) zapisywane w data/app_settings.json."""

    def __init__(self, repository: SettingsRepository, yolo_models: list[YoloModelOption] | None = None,
                 on_change: Callable[[AiSettings], None] | None = None):
        self.repository = repository
        self.on_change = on_change  # np. kolejkowanie wysyłki ustawień do API
        self.yolo_models = yolo_models if yolo_models is not None else discover_yolo_models()
        defaults = AiSettings(
            sensitivity=config.DEFAULT_SENSITIVITY,
            yolo_model=config.DEFAULT_YOLO_MODEL,
            augmentation=config.DEFAULT_AUGMENTATION,
            night_yolo_model=config.DEFAULT_NIGHT_YOLO_MODEL,
        )
        self.current = self._sanitize(repository.load(defaults), defaults)

    def _sanitize(self, settings: AiSettings, defaults: AiSettings) -> AiSettings:
        if self.find_yolo_model(settings.yolo_model) is None:
            logger.warning("Brak modelu YOLO %s — używam %s", settings.yolo_model, defaults.yolo_model)
            settings = replace(settings, yolo_model=defaults.yolo_model)
        if settings.night_yolo_model and self.find_yolo_model(settings.night_yolo_model) is None:
            logger.warning("Brak nocnego modelu YOLO %s — w nocy używam modelu dziennego", settings.night_yolo_model)
            settings = replace(settings, night_yolo_model="")
        return replace(settings, sensitivity=get_profile(settings.sensitivity).level)

    @property
    def profile(self) -> SensitivityProfile:
        return get_profile(self.current.sensitivity)

    def face_threshold(self, settings: AiSettings | None = None) -> float:
        settings = settings or self.current
        return round(config.FACE_THRESHOLD * get_profile(settings.sensitivity).threshold_factor, 4)

    def find_yolo_model(self, model_id: str) -> YoloModelOption | None:
        return next((option for option in self.yolo_models if option.id == model_id), None)

    def yolo_model_path(self, settings: AiSettings | None = None) -> str:
        option = self.find_yolo_model((settings or self.current).yolo_model)
        return option.path if option else config.resolve_model_path()

    def night_yolo_model_path(self, settings: AiSettings | None = None) -> str | None:
        """Ścieżka modelu nocnego albo None, gdy w nocy ma działać model dzienny."""
        settings = settings or self.current
        if not settings.night_yolo_model or settings.night_yolo_model == settings.yolo_model:
            return None
        option = self.find_yolo_model(settings.night_yolo_model)
        return option.path if option else None

    def save(self, settings: AiSettings) -> None:
        self.repository.save(settings)
        self.current = settings
        logger.info("Zapisano ustawienia AI: %s", settings)
        if self.on_change is not None:
            self.on_change(settings)
