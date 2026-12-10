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
APP_SETTINGS_PATH = DATA_DIR / "app_settings.json"   # ustawienia AI zmieniane z poziomu aplikacji
STATION_SETTINGS_PATH = DATA_DIR / "station_settings.json"  # ustawienia tej stacji (np. automatyczne wylogowanie)
DEVICE_CREDENTIALS_PATH = DATA_DIR / "device.json"    # parowanie z API (klucz stacji w Menedżerze poświadczeń)
MODELS_DIR = APP_ROOT / "models"
TRAINED_YOLO_DIR = PROJECT_ROOT / "models" / "YOLO"   # modele z części badawczej (runs/*/weights/best.pt)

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
# YOLO: 4 modele z preselekcji benchmarku ChokePoint (scripts/Benchmark_ChokePoint/results/komponenty_2026-11-16_2154);
# pozostałe z części badawczej (yolo11m/s, yolov10m/s) były zdominowane: gorsza jakość przy tej samej szybkości.
# id -> (plik w Guardian.Desktop/models, opis). Recall głowy: dzień P1 / P2, symulowana noc P1 / P2.
YOLO_MODELS = {
    "yolo26m": ("yolo26m.pt", "najlepszy dzień i noc (dzień 96% / 82%, noc 18% / 27%) — domyślny"),
    "yolov8m": ("yolov8m.pt", "najdokładniejszy w dzień (najmniej fałszywych głów), słaby w nocy (10% / 3%)"),
    "yolo26s": ("yolo26s.pt", "szybszy kompromis (CPU ok. 29 kl./s), w nocy prawie nie wykrywa głów"),
    "yolov8n": ("yolov8n.pt", "najszybszy (CPU ok. 53 kl./s) — dla stacji bez karty graficznej"),
}
DEFAULT_YOLO_MODEL = "yolo26m"
# Jeden model na całą dobę: jeśli istnieje wersja po fine-tuningu na mieszance dzień + noc
# (models/YOLO/<model>-night_*/weights/best.pt, scripts/YOLO/YOLO_Night_FineTuning*.ipynb), aplikacja oferuje ją
# zamiast modelu bazowego. Osobnego modelu nocnego i przełączania dzień/noc nie ma.
DEFAULT_NIGHT_YOLO_MODEL = ""
DEFAULT_AUGMENTATION = True

# --- Detekcja ruchu -----------------------------------------------------------
MOTION_DIFF_THRESHOLD = 25          # próg różnicy jasności piksela (0-255)
AI_HOLD_SECONDS = 3.0               # jak długo YOLO działa po ustaniu ruchu / zniknięciu osoby

# --- YOLO (dataset Person&Head) -----------------------------------------------
# Klasy są odczytywane z nazw w modelu ("person", "head"); te ID to tylko wartości awaryjne.
YOLO_PERSON_CLASS_ID = 0
YOLO_HEAD_CLASS_ID = 1
# Klatka nocna (przełączenie na model nocny): obraz prawie bez koloru (kamera w trybie IR)
# albo bardzo ciemny. Wartości w skali 0-255, liczone na zmniejszonej klatce.
NIGHT_MAX_COLOR = 1.5               # średnia różnica między kanałami RGB (IR: ~0; dzień w ChokePoint P1: >= 4)
NIGHT_MAX_BRIGHTNESS = 60.0         # średnia jasność (luma)

# --- Rozpoznawanie twarzy -----------------------------------------------------
DEEPFACE_BACKEND = "skip"           # twarz jest już wycięta przez YOLO
MIN_FACE_SIZE = 60                  # px — mniejsze twarze są nieczytelne
FACE_CROP_MARGIN = 10
MAX_FACES_PER_FRAME = 5

# Model DeepFace: SFace — jedyny używany (benchmark ChokePoint 16.11.2026,
# scripts/Benchmark_ChokePoint/results/komponenty_2026-11-16_2154, wycinek z ground truth, 6 modeli):
#   najlepszy w nocy w obu scenariuszach, najlepszy lub drugi w dzień i najszybszy (~20 ms na twarz).
#   Facenet512 w symulowanej nocy przyjmował 77–91% obcych jako domowników, VGG-Face w P2 19% już w dzień,
#   pozostałe (Facenet, ArcFace, GhostFaceNet) były gorsze we wszystkich warunkach.
# Próg odległości kosinusowej (dla czułości 3, skalowany przez profil czułości) dobrany na zapisanych
# odległościach: dzień TAR 68% / 39% (P1 / P2) przy FAR 8,6% / 2,4%, noc FAR ≈ 0%.
# Próg zalecany przez DeepFace (0,593) jest za wysoki dla wycinków bez wyrównania twarzy (FAR 95%).
FACE_MODEL = "SFace"
FACE_THRESHOLD = 0.34

# --- Zdarzenia i nagrania -----------------------------------------------------
PRE_EVENT_SECONDS = 3.0             # bufor nagrania sprzed wykrycia
EVENT_GRACE_SECONDS = 3.0           # koniec zdarzenia po tylu sekundach bez osób
MAX_EVENT_SECONDS = 30.0
FALLBACK_RECORDING_FPS = 15.0


def resolve_model_path(model_id: str = DEFAULT_YOLO_MODEL) -> str:
    """Ścieżka pliku modelu YOLO z YOLO_MODELS (Guardian.Desktop/models)."""
    path = MODELS_DIR / YOLO_MODELS[model_id][0]
    if not path.exists():
        raise FileNotFoundError(f"Brak modelu YOLO {model_id}: {path}")
    return str(path)
