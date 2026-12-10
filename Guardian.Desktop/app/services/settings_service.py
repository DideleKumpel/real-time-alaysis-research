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
    """Jeden model YOLO na całą dobę dla każdego z 4 modeli benchmarku.

    Gdy istnieje wersja po fine-tuningu na mieszance dzień + noc (models/YOLO/<model>-night_*), jest oferowana zamiast
    modelu bazowego (najnowsza, np. V2 przed V1). Bez niej oferowany jest model bazowy z Guardian.Desktop/models.
    """
    options = []
    for model_id, (file, description) in config.YOLO_MODELS.items():
        tuned = sorted(config.TRAINED_YOLO_DIR.glob(f"{model_id}-night_*/weights/best.pt")) if config.TRAINED_YOLO_DIR.exists() else []
        if tuned:
            weights = tuned[-1]
            run = weights.parent.parent.name
            options.append(YoloModelOption(id=run, label=f"{model_id} — po fine-tuningu dzień + noc ({run})",
                                           path=str(weights)))
        elif (config.MODELS_DIR / file).exists():
            options.append(YoloModelOption(id=model_id, label=f"{model_id} — {description}", path=str(config.MODELS_DIR / file)))
    return options


def base_model_id(model_id: str) -> str:
    """'yolo26m-night_V1_...' -> 'yolo26m'; 'yolo26m' -> 'yolo26m'."""
    return model_id.split("-night_")[0]


def legacy_model_id(model_id: str) -> str:
    """Identyfikatory z poprzednich wersji: 'best.pt' (yolo26s), 'yolo26m.pt', 'yolov8m_V1_S10000_E150_IMG800'."""
    if model_id == "best.pt":
        return "yolo26s"
    stem = model_id.removesuffix(".pt").split("_")[0]
    return stem if stem in config.YOLO_MODELS and "-night" not in model_id else model_id


class SettingsService:
    """Bieżące ustawienia AI (czułość, model YOLO, augmentacja) zapisywane w data/app_settings.json."""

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
        # Jeden model na całą dobę: dawny osobny model nocny jest ignorowany.
        settings = replace(settings, yolo_model=legacy_model_id(settings.yolo_model), night_yolo_model="")
        option = self.find_yolo_model(settings.yolo_model) or self._option_for_base(settings.yolo_model)
        if option is None:
            option = self._option_for_base(defaults.yolo_model) or (self.yolo_models[0] if self.yolo_models else None)
            logger.warning("Brak modelu YOLO %s — używam %s", settings.yolo_model, option.id if option else defaults.yolo_model)
        settings = replace(settings, yolo_model=option.id if option else defaults.yolo_model)
        return replace(settings, sensitivity=get_profile(settings.sensitivity).level)

    def _option_for_base(self, model_id: str) -> YoloModelOption | None:
        """Model oferowany dla danego modelu bazowego (np. 'yolo26m' -> 'yolo26m-night_V1_...')."""
        base = base_model_id(model_id)
        return next((option for option in self.yolo_models if base_model_id(option.id) == base), None)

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
        """Brak osobnego modelu nocnego: wybrany model działa w dzień i w nocy."""
        return None

    def save(self, settings: AiSettings) -> None:
        self.repository.save(settings)
        self.current = settings
        logger.info("Zapisano ustawienia AI: %s", settings)
        if self.on_change is not None:
            self.on_change(settings)
