from dataclasses import dataclass


@dataclass(frozen=True)
class AiSettings:
    """Ustawienia AI wybierane przez administratora w aplikacji."""

    sensitivity: int = 3          # 1-5 (app/config/sensitivity.py)
    yolo_model: str = "yolo26m"   # model YOLO (app/config/settings.py: YOLO_MODELS)
    augmentation: bool = True     # czy porównywać także z wariantami zdjęć o obniżonej jakości
    night_yolo_model: str = ""    # model YOLO dla klatek nocnych (IR / ciemno); "" = ten sam co w dzień


@dataclass(frozen=True)
class YoloModelOption:
    id: str
    label: str
    path: str
    night_only: bool = False      # model po fine-tuningu nocnym — tylko do wyboru jako model nocny
