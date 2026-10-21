"""Centralna konfiguracja aplikacji desktopowej Guardian.

Wszystkie progi i ścieżki są tutaj — moduły z `ai/` dostają wartości przez
konstruktory (wstrzykiwane w `app/bootstrap.py`), więc nie importują konfiguracji.
"""

from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = APP_ROOT.parent

# --- Ścieżki danych -----------------------------------------------------------
DATA_DIR = APP_ROOT / "data"
DATABASE_PATH = DATA_DIR / "guardian.db"
CAMERA_REGISTRY_PATH = DATA_DIR / "camera_registry.json"
RECORDINGS_DIR = DATA_DIR / "recordings"
THUMBNAILS_DIR = DATA_DIR / "thumbnails"
FACES_DIR = DATA_DIR / "faces"
LOGS_DIR = DATA_DIR / "logs"
LEGACY_FACE_DB_PATH = DATA_DIR / "face_database.pkl"
APP_SETTINGS_PATH = DATA_DIR / "app_settings.json"   # ustawienia AI zmieniane z poziomu aplikacji
STATION_SETTINGS_PATH = DATA_DIR / "station_settings.json"  # ustawienia tej stacji (np. automatyczne wylogowanie)
DEVICE_CREDENTIALS_PATH = DATA_DIR / "device.json"    # parowanie z API (klucz stacji w Menedżerze poświadczeń)
MODELS_DIR = APP_ROOT / "models"
TRAINED_YOLO_DIR = PROJECT_ROOT / "models" / "YOLO"   # modele z części badawczej (runs/*/weights/best.pt)
YOLO_COMPARISON_CSV = TRAINED_YOLO_DIR / "comperason" / "tabela_zbiorcza.csv"

# --- Guardian.API ---------------------------------------------------------------
APP_VERSION = "2.0.0"
# Domyślny adres w kreatorze (profil "http" z Guardian.API/Properties/launchSettings.json).
# W środowisku produkcyjnym używaj https://; certyfikat deweloperski .NET nie jest zaufany dla Pythona.
API_DEFAULT_URL = "http://localhost:5138"
API_CONNECT_TIMEOUT = 5.0
API_TIMEOUT = 30.0
API_UPLOAD_TIMEOUT = 60.0
API_VERIFY_TLS = True
SYNC_LOOP_SECONDS = 5.0
SYNC_HEARTBEAT_SECONDS = 60.0
SYNC_FACES_SECONDS = 30.0

# --- Kamery -------------------------------------------------------------------
CAPTURE_WIDTH = 1280
CAPTURE_HEIGHT = 720
CAMERA_RECONNECT_SECONDS = 5.0
ANALYSIS_MAX_FPS = 10.0

# --- Ustawienia domyślne (zmieniane w aplikacji: ekran "Ustawienia") ------------
DEFAULT_SENSITIVITY = 3             # 1-5, profile w app/config/sensitivity.py
DEFAULT_FACE_MODEL = "Facenet512"
DEFAULT_YOLO_MODEL = "best.pt"      # plik w Guardian.Desktop/models
DEFAULT_AUGMENTATION = True

# --- Detekcja ruchu -----------------------------------------------------------
MOTION_DIFF_THRESHOLD = 25          # próg różnicy jasności piksela (0-255)
AI_HOLD_SECONDS = 3.0               # jak długo YOLO działa po ustaniu ruchu / zniknięciu osoby

# --- YOLO (dataset Person&Head) -----------------------------------------------
# Klasy są odczytywane z nazw w modelu ("person", "head"); te ID to tylko wartości awaryjne.
YOLO_PERSON_CLASS_ID = 0
YOLO_HEAD_CLASS_ID = 1

# --- Rozpoznawanie twarzy -----------------------------------------------------
DEEPFACE_BACKEND = "skip"           # twarz jest już wycięta przez YOLO
MIN_FACE_SIZE = 60                  # px — mniejsze twarze są nieczytelne
FACE_CROP_MARGIN = 10
MAX_FACES_PER_FRAME = 5

# Modele DeepFace: (bazowy próg odległości kosinusowej rekomendowany przez DeepFace, opis).
# Próg jest dodatkowo skalowany przez poziom czułości.
# Lista zawiera modele sprawdzone na wycinkach głowy z YOLO (bez wyrównania twarzy) — test 19.10.2026:
# 6 zdjęć domownika z kamery 1, 12 klatek z kamery 0, 298 obcych z LFW:
#   Facenet512: rozpoznanie z kamery 0 58% (75% z augmentacją), obcy uznani za domownika 0%
#   Facenet:    rozpoznanie 25% (42% z augmentacją), obcy uznani za domownika 0% (4% z augmentacją)
#   ArcFace:    obcy uznani za domownika ~77% — wymaga wyrównanej twarzy, dlatego pominięty.
FACE_MODELS = {
    "Facenet512": (0.30, "512 wymiarów, najlepszy w testach (domyślny)"),
    "Facenet": (0.40, "128 wymiarów, szybszy, mniej dokładny"),
}

# --- Zdarzenia i nagrania -----------------------------------------------------
PRE_EVENT_SECONDS = 3.0             # bufor nagrania sprzed wykrycia
EVENT_GRACE_SECONDS = 3.0           # koniec zdarzenia po tylu sekundach bez osób
MAX_EVENT_SECONDS = 30.0
FALLBACK_RECORDING_FPS = 15.0


def resolve_model_path(model_name: str = DEFAULT_YOLO_MODEL) -> str:
    candidates = [
        APP_ROOT / "models" / model_name,
        APP_ROOT / model_name,
        PROJECT_ROOT / "scripts" / "ProofOfCOncepts" / model_name,
        Path.cwd() / model_name,
    ]

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)

    raise FileNotFoundError(
        f"Model AI '{model_name}' not found. Expected in: {[str(p) for p in candidates]}"
    )
