from dataclasses import dataclass


@dataclass(frozen=True)
class AiSettings:
    """Ustawienia AI wybierane przez administratora w aplikacji."""

    sensitivity: int = 3          # 1-5 (app/config/sensitivity.py)
    yolo_model: str = "yolo26m"   # model YOLO (app/config/settings.py: YOLO_MODELS)
    augmentation: bool = True     # czy porównywać także z wariantami zdjęć o obniżonej jakości
    night_yolo_model: str = ""    # nieużywane (zgodność ze starym app_settings.json): jeden model na całą dobę


@dataclass(frozen=True)
class YoloModelOption:
    id: str
    label: str
    path: str
    night_only: bool = False      # nieużywane: modele po fine-tuningu nocnym działają całą dobę
