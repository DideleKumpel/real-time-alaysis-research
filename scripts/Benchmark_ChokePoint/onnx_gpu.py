"""YOLO i SFace w ONNX Runtime na karcie graficznej (CUDA) — druga część testu obciążenia (load_test.py --engine onnx-gpu).

Klasy dziedziczą po klasach aplikacji i podmieniają tylko silnik obliczeń:
  - OnnxGpuYoloDetector  — `detect` (w tym przełączanie modelu dzień / noc) pozostaje z YoloDetector,
  - OnnxGpuFaceEmbedder  — wycinek nadal przygotowuje DeepFace, podmieniany jest tylko `forward` modelu SFace
                           (w aplikacji liczy go OpenCV na procesorze).

„W pełni na GPU” = każda operacja obu sieci działa na CUDA. Sesje mają wyłączone przejście na procesor
(`session.disable_cpu_ep_fallback`), więc gdy jakaś operacja nie ma wersji CUDA, test kończy się błędem,
zamiast po cichu liczyć część sieci na CPU. Na procesorze zostaje to, co nie jest siecią: odczyt klatki, detekcja
ruchu, skalowanie obrazu, wycinanie twarzy i porównanie embeddingów (tak samo jak w wersji PyTorch).

Modele YOLO są eksportowane do rozmiaru, którego PyTorch używa dla klatek 800×600 (np. 608×800, nie 800×800),
dzięki czemu oba silniki liczą ten sam obraz. Eksport trafia do cache/onnx_gpu/ (folder models/ się nie zmienia).
"""

from __future__ import annotations

import base64
import hashlib
import importlib.metadata
import math
import shutil
from contextlib import contextmanager
from pathlib import Path

import numpy as np

import bench_config as cfg  # ustawia też YOLO_AUTOINSTALL=false

from ai.face_embedder import FaceEmbedder  # noqa: E402
from ai.yolo_detector import YoloDetector, resolve_class_ids  # noqa: E402

CACHE = cfg.BENCH_DIR / "cache" / "onnx_gpu"
FRAME_SIZE = (600, 800)              # wysokość, szerokość klatek ChokePoint
STRIDE = 32
# Domyślny opset Ultralytics (22) zostawia MaxPool na procesorze, bo ONNX Runtime nie ma jego wersji CUDA.
# W opsecie 20 wszystkie operacje YOLO działają na karcie.
OPSET = 20
FACE_MODEL = "SFace"
REPAIR_COMMAND = "python -m pip install --force-reinstall --no-deps onnxruntime-gpu=="


# --------------------------------------------------------------------------------------------
# Kontrola środowiska i sesje tylko na CUDA
# --------------------------------------------------------------------------------------------
def check_environment() -> None:
    """Przerywa test, gdy ONNX Runtime nie może wiarygodnie liczyć na GPU."""
    import torch  # najpierw torch: ładuje biblioteki CUDA, z których korzysta też ONNX Runtime

    if not torch.cuda.is_available():
        raise SystemExit("ONNX na GPU: PyTorch nie widzi karty graficznej (CUDA).")
    try:
        dist = importlib.metadata.distribution("onnxruntime-gpu")
    except importlib.metadata.PackageNotFoundError:
        raise SystemExit("ONNX na GPU: brak pakietu onnxruntime-gpu.") from None
    try:
        importlib.metadata.distribution("onnxruntime")
    except importlib.metadata.PackageNotFoundError:
        pass
    else:
        raise SystemExit("ONNX na GPU: pakiety onnxruntime i onnxruntime-gpu są zainstalowane jednocześnie. "
                         "Odinstaluj oba i zainstaluj tylko onnxruntime-gpu.")
    changed = _changed_files(dist)
    if changed:
        raise SystemExit(
            f"ONNX na GPU: pliki pakietu onnxruntime-gpu są zmienione lub ich brakuje: {', '.join(changed[:5])}. Wyniki nie byłyby "
            f"wiarygodne. Zamknij wszystkie notatniki i Guardiana, a potem uruchom:\n  {REPAIR_COMMAND}{dist.version}")
    import onnxruntime as ort

    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise SystemExit("ONNX na GPU: onnxruntime-gpu nie ma CUDAExecutionProvider.")


def _changed_files(dist) -> list[str]:
    """Pliki pakietu, które nie zgadzają się z sumami kontrolnymi z instalacji (np. nadpisane przez onnxruntime na CPU)."""
    changed = []
    for file in dist.files or []:
        if not file.hash:
            continue
        path = Path(file.locate())
        if not path.exists():
            changed.append(str(file))
            continue
        with path.open("rb") as fh:
            digest = hashlib.file_digest(fh, file.hash.mode).digest()
        if base64.urlsafe_b64encode(digest).rstrip(b"=").decode() != file.hash.value:
            changed.append(str(file))
    return changed


def cuda_session(path: str | Path, session_class=None):
    """Sesja ONNX Runtime bez możliwości przejścia na CPU."""
    import torch  # noqa: F401  (biblioteki CUDA)
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    return (session_class or ort.InferenceSession)(
        str(path), sess_options=options, providers=[("CUDAExecutionProvider", {"device_id": 0})])


@contextmanager
def _ultralytics_cuda_sessions():
    """Ultralytics samo tworzy sesję (z CPU jako zapasem) — na czas ładowania podstawiamy sesję tylko na CUDA."""
    import onnxruntime as ort

    original = ort.InferenceSession
    ort.InferenceSession = lambda path, *_, **__: cuda_session(path, original)
    try:
        yield
    finally:
        ort.InferenceSession = original


# --------------------------------------------------------------------------------------------
# YOLO
# --------------------------------------------------------------------------------------------
def input_shape(imgsz: int, frame_size: tuple[int, int] = FRAME_SIZE) -> tuple[int, int]:
    """Rozmiar wejścia (wys., szer.), do którego PyTorch sprowadza klatkę: dłuższy bok = imgsz, krótszy do wielokrotności 32."""
    scale = imgsz / max(frame_size)
    return tuple(math.ceil(round(side * scale) / STRIDE) * STRIDE for side in frame_size)


def export_yolo(pt_path: Path) -> tuple[Path, tuple[int, int]]:
    """Eksport .pt → ONNX (FP32). Nazwa folderu zawiera skrót wag, więc po podmianie modelu powstaje nowy eksport."""
    from ultralytics import YOLO

    digest = hashlib.md5(pt_path.read_bytes()).hexdigest()[:10]
    name = pt_path.parents[1].name if pt_path.stem == "best" else pt_path.stem
    work = CACHE / f"{name}_{digest}"
    work.mkdir(parents=True, exist_ok=True)
    pt_copy = work / "model.pt"
    if not pt_copy.exists():
        shutil.copy2(pt_path, pt_copy)
    model = YOLO(str(pt_copy))
    shape = input_shape(int(model.overrides.get("imgsz", 640)))
    target = work / f"model_{shape[0]}x{shape[1]}_opset{OPSET}.onnx"
    if not target.exists():
        print(f"Eksport do ONNX {shape[0]}×{shape[1]}: {name}", flush=True)
        out = model.export(format="onnx", imgsz=list(shape), device="cpu", simplify=True, dynamic=False,
                           opset=OPSET, verbose=False)
        Path(out).replace(target)
    return target, shape


class _OnnxGpuYolo:
    """Model wołany tak samo jak `YOLO(...)` w YoloDetector.detect, ale zawsze na karcie i w rozmiarze z eksportu."""

    def __init__(self, pt_path: str):
        from ultralytics import YOLO

        self.onnx_path, self.shape = export_yolo(Path(pt_path))
        self.yolo = YOLO(str(self.onnx_path), task="detect")
        with _ultralytics_cuda_sessions():       # pierwsze wywołanie tworzy sesję i rozgrzewa model
            self(np.zeros((*FRAME_SIZE, 3), dtype=np.uint8), verbose=False)
        backend = self.yolo.predictor.model
        providers = backend.session.get_providers()
        if providers[0] != "CUDAExecutionProvider" or not backend.use_io_binding:
            raise RuntimeError(f"{self.onnx_path.name}: model nie działa w całości na GPU (providers: {providers}, "
                               f"IO binding: {backend.use_io_binding}).")
        self.names = backend.names

    def __call__(self, frame, **kwargs):
        import torch

        results = self.yolo(frame, device=0, imgsz=list(self.shape), **kwargs)
        # Wyjście ONNX Runtime trafia zawsze do tego samego bufora na karcie. Czekamy (pod blokadą detektora), aż ramki
        # zostaną z niego skopiowane — inaczej klatka z następnej kamery mogłaby je nadpisać.
        torch.cuda.synchronize()
        return results


class OnnxGpuYoloDetector(YoloDetector):
    def _swap(self, model_path: str) -> None:
        with self._lock:
            model = _OnnxGpuYolo(model_path)
            person_id, head_id = resolve_class_ids(model.names, self.person_class_id, self.head_class_id)
            self.model, self.model_path = model, model_path
            self.person_class_id, self.head_class_id = person_id, head_id

    def _swap_night(self, model_path: str) -> None:
        with self._lock:
            model = _OnnxGpuYolo(model_path)
            person_id, head_id = resolve_class_ids(model.names, self.person_class_id, self.head_class_id)
            self.night_model, self.night_model_path = model, model_path
            self.night_person_class_id, self.night_head_class_id = person_id, head_id


# --------------------------------------------------------------------------------------------
# SFace
# --------------------------------------------------------------------------------------------
def _sface_client():
    from deepface.modules import modeling
    return modeling.build_model(task="facial_recognition", model_name=FACE_MODEL)


class OnnxGpuFaceEmbedder(FaceEmbedder):
    """SFace z tego samego pliku .onnx, którego używa DeepFace, ale liczony przez ONNX Runtime na GPU.

    DeepFace trzyma jeden obiekt modelu na proces, dlatego `forward` jest podmieniany tylko na czas `embed`
    (pod blokadą) — zwykły FaceEmbedder w tym samym procesie nadal liczy przez OpenCV.
    """

    def __init__(self, model_name: str = FACE_MODEL, detector_backend: str = "skip", lock=None):
        if model_name != FACE_MODEL:
            raise ValueError(f"ONNX na GPU obsługuje tylko {FACE_MODEL} (model aplikacji), a nie {model_name}.")
        super().__init__(model_name, detector_backend, lock)
        self._session = None

    def load(self) -> None:
        if self._session is not None:
            return
        super().load()               # pobiera wagi i tworzy klienta DeepFace
        from deepface.commons import weight_utils
        from deepface.models.facial_recognition.SFace import WEIGHTS_URL

        weights = weight_utils.download_weights_if_necessary(file_name=Path(WEIGHTS_URL).name, source_url=WEIGHTS_URL)
        with self._lock:
            session = cuda_session(weights)
            self._input, self._output = session.get_inputs()[0].name, session.get_outputs()[0].name
            self._session = session
            self._forward(np.zeros((1, 112, 112, 3), dtype=np.float32))      # rozgrzewka

    def _forward(self, img: np.ndarray):
        # Jak FaceRecognizerSF.feature w OpenCV: obraz BGR 0-255 → RGB, NCHW, bez normalizacji (jest w modelu).
        # float32, bo tak samo działa blobFromImage; obcięcie do uint8 jak w SFaceClient.forward.
        blob = (img * 255).astype(np.uint8)[..., ::-1].transpose(0, 3, 1, 2).astype(np.float32)
        vectors = np.concatenate([self._session.run([self._output], {self._input: np.ascontiguousarray(blob[i:i + 1])})[0]
                                  for i in range(len(blob))])
        return vectors[0].tolist() if len(vectors) == 1 else vectors.tolist()

    def embed(self, face_bgr: np.ndarray) -> np.ndarray | None:
        if self._session is None:
            raise RuntimeError("Model SFace (ONNX na GPU) nie został załadowany.")
        with self._lock:
            client = _sface_client()
            client.forward = self._forward
            try:
                results = self._deepface.represent(img_path=face_bgr, model_name=self.model_name,
                                                   detector_backend=self.detector_backend,
                                                   enforce_detection=False, align=True)
            finally:
                del client.forward    # wraca metoda klasy (OpenCV)
        # Bez przechwytywania wyjątków (inaczej niż w aplikacji): błąd GPU ma przerwać test, a nie dać „nieczytelną twarz”.
        return np.asarray(results[0]["embedding"], dtype=np.float32) if results else None
