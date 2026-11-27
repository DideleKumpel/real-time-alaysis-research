from __future__ import annotations

from dataclasses import replace
from typing import Callable

from app.config import settings as config
from app.config.sensitivity import SensitivityProfile, get_profile
from app.models.app_settings import AiSettings, YoloModelOption
from app.repositories.settings_repository import SettingsRepository
from core.logger import get_logger

logger = get_logger(__name__)


def discover_yolo_models() -> list[YoloModelOption]:
    """4 modele z benchmarku (Guardian.Desktop/models) i ich wersje po fine-tuningu nocnym (models/YOLO/*-night_*)."""
    options = [
        YoloModelOption(id=model_id, label=f"{model_id} — {description}", path=str(config.MODELS_DIR / file))
        for model_id, (file, description) in config.YOLO_MODELS.items()
        if (config.MODELS_DIR / file).exists()
    ]
    if config.TRAINED_YOLO_DIR.exists():
        for weights in sorted(config.TRAINED_YOLO_DIR.glob("*-night_*/weights/best.pt")):
            run = weights.parent.parent.name
            base = run.split("-night_")[0]
            if base in config.YOLO_MODELS:
                options.append(YoloModelOption(id=run, label=f"{base}-night — po fine-tuningu na noc ({run})",
                                               path=str(weights), night_only=True))
    return options


def legacy_model_id(model_id: str) -> str:
    """Identyfikatory z poprzednich wersji: 'best.pt' (yolo26s), 'yolo26m.pt', 'yolov8m_V1_S10000_E150_IMG800'."""
    if model_id == "best.pt":
        return "yolo26s"
    stem = model_id.removesuffix(".pt").split("_")[0]
    return stem if stem in config.YOLO_MODELS and "-night" not in model_id else model_id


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
        settings = replace(settings, yolo_model=legacy_model_id(settings.yolo_model),
                           night_yolo_model=legacy_model_id(settings.night_yolo_model))
        option = self.find_yolo_model(settings.yolo_model)
        if option is None or option.night_only:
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

    @property
    def day_models(self) -> list[YoloModelOption]:
        return [option for option in self.yolo_models if not option.night_only]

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
