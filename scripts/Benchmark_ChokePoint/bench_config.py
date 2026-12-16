"""Konfiguracja benchmarku ChokePoint (ścieżki, modele, parametry protokołu).

Wartości progów i reguł zdarzeń NIE są tu kopiowane — są czytane z konfiguracji
Guardian.Desktop (app/config/settings.py, app/config/sensitivity.py), żeby benchmark
mierzył dokładnie to, co działa w aplikacji.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Ultralytics przy modelu ONNX na CPU samo doinstalowuje pakiet onnxruntime, który nadpisuje pliki onnxruntime-gpu.
# Ustawiane tutaj, bo ten moduł jest importowany przed ultralytics.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

BENCH_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BENCH_DIR.parents[1]                 # real-time-alaysis-research/
DESKTOP_DIR = PROJECT_ROOT / "Guardian.Desktop"

if str(DESKTOP_DIR) not in sys.path:
    sys.path.insert(0, str(DESKTOP_DIR))

from app.config import settings as app_settings      # noqa: E402
from app.config.sensitivity import get_profile       # noqa: E402

# --- Dane -----------------------------------------------------------------------
DATASET_DIR = PROJECT_ROOT / "datasets" / "ChokePoint"
RESULTS_DIR = BENCH_DIR / "results"
FPS_DATASET = 30.0                                   # ChokePoint: 30 kl./s, 800x600

# --- Scenariusze (osobne testy z osobnymi raportami) ----------------------------------
# Rejestracja domowników (galeria) zawsze z sesji S1 danego portalu, testy z pozostałych sesji.
from dataclasses import dataclass  # noqa: E402


@dataclass(frozen=True)
class Scenario:
    key: str
    label: str
    portal: str
    enroll_sessions: tuple[str, ...]
    probe_sessions: tuple[str, ...]
    direction: str = "E"

    def matches(self, seq, role: str) -> bool:
        sessions = self.enroll_sessions if role == "enroll" else self.probe_sessions
        return seq.portal == self.portal and seq.direction == self.direction and seq.session in sessions


SCENARIOS: dict[str, Scenario] = {
    "p1": Scenario("p1", "Portal 1 — wnętrze, sztuczne oświetlenie", "P1", ("S1",), ("S2", "S3", "S4")),
    "p2": Scenario("p2", "Portal 2 — wnętrze ze światłem z zewnątrz (zmienne oświetlenie)", "P2", ("S1",), ("S2", "S3", "S4")),
}
DEFAULT_SCENARIO = "p1"
ENROLL_SAMPLES_PER_PERSON = 6                        # jak w teście z README (6 zdjęć domownika)
HOUSEHOLD_SIZE = 10                                  # ilu z ok. 25 osób to „domownicy”, reszta = obcy

# Tempo analizy jak w aplikacji: maks. ANALYSIS_MAX_FPS (10 kl./s) z nagrania 30 kl./s -> co 3. klatka.
ANALYSIS_MAX_FPS = app_settings.ANALYSIS_MAX_FPS
FRAME_STEP = max(1, round(FPS_DATASET / ANALYSIS_MAX_FPS))
BACKGROUND_FRAMES_PER_SEQUENCE = 10                  # puste klatki (pierwsze 100 w sekwencji) do pomiaru fałszywych detekcji
PASS_GAP_FRAMES = 30                                 # przerwa w ground truth dłuższa niż 1 s = nowe przejście osoby

# --- Powtórzenia ----------------------------------------------------------------
REPEATS = 3
BASE_SEED = 2026

# --- Czułość (profil z aplikacji) ------------------------------------------------
SENSITIVITY_LEVEL = app_settings.DEFAULT_SENSITIVITY   # 3 = „Średnia”
PROFILE = get_profile(SENSITIVITY_LEVEL)

# --- Modele YOLO dostępne w programie ---------------------------------------------
def available_yolo_models() -> dict[str, Path]:
    """Modele aplikacji (Guardian.Desktop/models/*.pt, klucz desktop/<id>) i wszystkie z części badawczej (models/YOLO)."""
    models: dict[str, Path] = {}
    for path in sorted(app_settings.MODELS_DIR.glob("*.pt")):
        models[f"desktop/{path.stem}"] = path
    for path in sorted(app_settings.TRAINED_YOLO_DIR.glob("*/weights/best.pt")):
        models[path.parents[1].name.split("_")[0]] = path   # np. "yolov8m"
    return models


# Preselekcja na podstawie wyników treningu (models/YOLO/comperason/tabela_zbiorcza.csv):
# odrzucone modele zdominowane (gorsze i wolniejsze od innego); desktop/<model> = 4 modele aplikacji (te same pliki co models/YOLO).
BASE_YOLO = ("yolo26m", "yolov8m", "yolo26s", "yolov8n")

# Wersje po fine-tuningu na noc (models/YOLO/<model>-night_*, scripts/YOLO/YOLO_Night_FineTuning*.ipynb).
NIGHT_SUFFIX = "-night"
NIGHT_YOLO = tuple(name + NIGHT_SUFFIX for name in BASE_YOLO)

# Domyślny zestaw benchmarków: modele bazowe i nocne, wszystkie w dzień i w nocy (porównanie przed / po fine-tuningu).
PRESELECTED_YOLO = BASE_YOLO + NIGHT_YOLO
QUICK_YOLO = ("yolo26s", "yolo26s-night")            # test działania (--quick)


def night_counterpart(yolo: str) -> str | None:
    """Nazwa wersji nocnej modelu: 'desktop/yolo26m' i 'yolo26m' -> 'yolo26m-night'; None dla pozostałych."""
    name = yolo.removeprefix("desktop/") + NIGHT_SUFFIX
    return name if name in NIGHT_YOLO else None


def resolve_night_yolo(yolo: str, choice: str, available: dict[str, Path]) -> str | None:
    """Model dla klatek nocnych w parze z modelem dziennym (YoloDetector.night_model_path, jak w aplikacji).

    choice: 'auto' = wersja -night danego modelu, 'brak' = w nocy ten sam model co w dzień, inaczej nazwa modelu.
    """
    if choice == "brak":
        return None
    if choice == "auto":
        night = night_counterpart(yolo)
        if night is not None and night not in available:
            raise SystemExit(f"Brak modelu nocnego {night} w models/YOLO (wybierz model nocny 'brak', żeby go pominąć).")
        return night
    if choice not in available:
        raise SystemExit(f"Nieznany model nocny: {choice}. Dostępne: {list(available)}")
    return None if choice == yolo else choice


def detector_kwargs(night_path: Path | None) -> dict:
    """Parametry YoloDetector jak w bootstrap.py: pewność, model nocny i progi rozpoznania klatki nocnej."""
    return {"confidence": YOLO_CONFIDENCE, "night_model_path": str(night_path) if night_path else None,
            "night_max_brightness": app_settings.NIGHT_MAX_BRIGHTNESS, "night_max_color": app_settings.NIGHT_MAX_COLOR}


# --- Modele twarzy -----------------------------------------------------------------
# Model z aplikacji (SFace) z jej progiem.
APP_FACE_MODELS: dict[str, float] = {app_settings.FACE_MODEL: app_settings.FACE_THRESHOLD}

# Modele dodatkowe (flaga --extra-face-models) do porównania. Facenet512/Facenet: progi z poprzednich wersji
# aplikacji; pozostałe: progi kosinusowe rekomendowane przez DeepFace.
EXTRA_FACE_MODELS: dict[str, float] = {
    "Facenet512": 0.30,
    "Facenet": 0.40,
    "ArcFace": 0.68,
    "VGG-Face": 0.68,
    "GhostFaceNet": 0.65,
}


def face_threshold(model_name: str) -> float:
    base = APP_FACE_MODELS.get(model_name, EXTRA_FACE_MODELS.get(model_name))
    if base is None:
        raise KeyError(f"Nieznany model twarzy: {model_name}")
    return round(base * PROFILE.threshold_factor, 4)   # tak jak SettingsService.face_threshold()


# --- Parametry pipeline'u (z aplikacji) ----------------------------------------------
MIN_FACE_SIZE = app_settings.MIN_FACE_SIZE
FACE_CROP_MARGIN = app_settings.FACE_CROP_MARGIN
MAX_FACES_PER_FRAME = app_settings.MAX_FACES_PER_FRAME
DEEPFACE_BACKEND = app_settings.DEEPFACE_BACKEND
YOLO_CONFIDENCE = PROFILE.yolo_confidence
USE_AUGMENTATION = app_settings.DEFAULT_AUGMENTATION
MOTION_DIFF_THRESHOLD = app_settings.MOTION_DIFF_THRESHOLD
AI_HOLD_SECONDS = app_settings.AI_HOLD_SECONDS
DEFAULT_YOLO = "desktop/" + Path(app_settings.YOLO_MODELS[app_settings.DEFAULT_YOLO_MODEL][0]).stem   # model domyślny aplikacji
# Model, którego aplikacja naprawdę używa przez całą dobę (Guardian.Desktop: discover_yolo_models): najnowsza wersja
# po fine-tuningu dzień + noc, a bez niej model bazowy. DEFAULT_YOLO zostaje do kalibracji ramki wzorcowej (NB03),
# żeby wyniki kolejnych wersji modeli były porównywalne.
APP_YOLO = night_counterpart(DEFAULT_YOLO) if night_counterpart(DEFAULT_YOLO) in available_yolo_models() else DEFAULT_YOLO
DEFAULT_FACE_MODEL = app_settings.FACE_MODEL
GRACE_SECONDS = app_settings.EVENT_GRACE_SECONDS
MAX_EVENT_SECONDS = app_settings.MAX_EVENT_SECONDS


def apply_device(device: str) -> str:
    """'cpu' ukrywa kartę przed PyTorch (YOLO) i TensorFlow (DeepFace). Wołać przed załadowaniem modeli."""
    import os
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    return device
