from dataclasses import dataclass


@dataclass(frozen=True)
class AiSettings:
    """Ustawienia AI wybierane przez administratora w aplikacji."""

    sensitivity: int = 3          # 1-5 (app/config/sensitivity.py)
    face_model: str = "Facenet"   # model DeepFace
    yolo_model: str = "best.pt"   # identyfikator modelu YOLO (SettingsService.yolo_models)
    augmentation: bool = True     # czy porównywać także z wariantami zdjęć o obniżonej jakości


@dataclass(frozen=True)
class YoloModelOption:
    id: str
    label: str
    path: str
