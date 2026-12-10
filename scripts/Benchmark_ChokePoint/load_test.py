"""Test obciążenia: 1, 2, 4, 8 kamer jednocześnie na jednym komputerze (serwerze stacji).

Każda symulowana kamera odtwarza inną sekwencję ChokePoint w czasie rzeczywistym (30 kl./s).
Obsługa kamery odwzorowuje `CameraWorker` z aplikacji (app/services/monitoring_service.py):

  - wątek przechwytywania podaje klatki w tempie kamery i nadpisuje „najnowszą klatkę”,
  - wątek analizy bierze najnowszą klatkę, woła `MonitoringPipeline.analyze` (ruch → YOLO → twarze)
    i odczekuje do 1 / ANALYSIS_MAX_FPS (10 kl./s), dokładnie jak `_analysis_loop`,
  - wszystkie kamery dzielą JEDEN pipeline, a YOLO i DeepFace jedną blokadę (jak w bootstrap.py),
    więc przy wielu kamerach analizy czekają na siebie — to właśnie mierzymy.

Pominięte względem aplikacji: zapis nagrań (ClipRecorder), UI i synchronizacja z API.

Przykłady:
    python load_test.py                                  # model domyślny aplikacji + jego wersja nocna, 1/2/4/8 kamer, dzień + noc, 3 przebiegi
    python load_test.py --yolo yolov8n yolo26s --face-models Facenet512
    python load_test.py --engine onnx-gpu                # część 2: ten sam test, YOLO i SFace w ONNX Runtime na GPU
    python load_test.py --all-models                     # wszystkie kombinacje (bardzo długo)
    python load_test.py --resume results\\load_2026-11-14_2200
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import bench_config as cfg  # noqa: E402
from chokepoint import Sequence, build_passes, discover, read_image  # noqa: E402
from night import DEFAULT_NIGHT, frame_seed, simulate_night  # noqa: E402
from progress import Heartbeat, Progress, say  # noqa: E402

from ai.face_embedder import FaceEmbedder  # noqa: E402
from ai.face_matcher import FaceMatcher  # noqa: E402
from ai.motion_detector import MotionDetector  # noqa: E402
from ai.pipeline import MonitoringPipeline  # noqa: E402
from ai.types import FaceStatus, FrameAnalysis, box_contains_point  # noqa: E402
from ai.yolo_detector import YoloDetector  # noqa: E402
from app.services.event_tracker import IncidentEventTracker  # noqa: E402

CAMERA_FPS = cfg.FPS_DATASET
NIGHT_CACHE = cfg.BENCH_DIR / "cache" / "night"


# --------------------------------------------------------------------------------------------
# Klatki nocne: generowane raz i zapisywane na dysk, żeby symulacja nocy nie obciążała
# procesora w trakcie pomiaru (prawdziwa kamera nocna nie kosztuje serwera nic więcej).
# --------------------------------------------------------------------------------------------
def night_path(seq: Sequence, n: int) -> Path:
    return NIGHT_CACHE / seq.name / f"{n:08d}.jpg"


def is_complete_jpeg(path: Path) -> bool:
    """Czy plik istnieje i jest pełnym JPEG-iem (znaczniki początku i końca). Szybkie: bez dekodowania obrazu.

    Przerwany zapis (restart, zanik prądu) zostawia plik pusty albo ucięty.
    """
    try:
        with path.open("rb") as fh:
            if fh.read(2) != b"\xff\xd8":
                return False
            fh.seek(-2, os.SEEK_END)
            return fh.read(2) == b"\xff\xd9"
    except OSError:
        return False


def prepare_night_cache(seqs: list[Sequence]) -> None:
    frames = [(s, n) for s in seqs for n in s.frame_files]
    with ThreadPoolExecutor(max_workers=max(2, (os.cpu_count() or 4) - 1)) as pool:
        complete = list(pool.map(lambda job: is_complete_jpeg(night_path(*job)), frames))
    jobs = [job for job, ok in zip(frames, complete) if not ok]
    if not jobs:
        return
    damaged = sum(night_path(*job).exists() for job in jobs)
    if damaged:
        print(f"Uszkodzone klatki nocne w cache: {damaged} — zostaną utworzone ponownie")
    print(f"Przygotowanie klatek nocnych: {len(jobs)} (jednorazowo, folder {NIGHT_CACHE})")

    def work(job):
        s, n = job
        out = night_path(s, n)
        out.parent.mkdir(parents=True, exist_ok=True)
        img = simulate_night(read_image(s.frame_files[n]), frame_seed(cfg.BASE_SEED, s.name, n), DEFAULT_NIGHT)
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 98])
        if not ok:
            raise IOError(f"Nie można zakodować klatki nocnej: {out}")
        tmp = out.with_suffix(".tmp")        # najpierw plik tymczasowy: przerwany zapis nie zostawi niepełnej klatki
        enc.tofile(str(tmp))
        os.replace(tmp, out)

    with ThreadPoolExecutor(max_workers=max(2, (os.cpu_count() or 4) - 1)) as pool:
        for i, _ in enumerate(pool.map(work, jobs), 1):
            if i % 2000 == 0:
                print(f"  {i}/{len(jobs)}")


# --------------------------------------------------------------------------------------------
# Symulowana kamera (odwzorowanie CameraWorker)
# --------------------------------------------------------------------------------------------
class SimCamera:
    def __init__(self, cam_id: str, seq: Sequence, condition: str, pipeline: MonitoringPipeline,
                 stop: threading.Event, max_fps: float, duration_s: float | None):
        self.cam_id, self.seq, self.condition, self.pipeline = cam_id, seq, condition, pipeline
        self.stop = stop
        self.min_interval = 1.0 / max_fps
        frames = sorted(seq.frame_files)
        if duration_s:
            frames = frames[: int(duration_s * CAMERA_FPS)]
        self.frames = frames
        self.captured = 0
        self.capture_late = 0          # klatki, których symulator nie zdążył odczytać z dysku w czasie
        self.records: list[dict] = []
        self.analyses: list[tuple[int, FrameAnalysis]] = []
        self._cond = threading.Condition()
        self._frame = None
        self._seq = 0
        self._done = False
        self.error: Exception | None = None   # błąd wątku kamery — przerywa cały scenariusz (patrz run_scenario)
        self.t_start = 0.0
        self.capture_thread = threading.Thread(target=self._guard, args=(self._capture_loop,), name=f"capture-{cam_id}", daemon=True)
        self.analysis_thread = threading.Thread(target=self._guard, args=(self._analysis_loop,), name=f"analysis-{cam_id}", daemon=True)

    def _load(self, n: int) -> np.ndarray:
        if self.condition == "night":
            return read_image(night_path(self.seq, n))
        return read_image(self.seq.frame_files[n])

    def start(self, t_start: float):
        self.t_start = t_start
        self.capture_thread.start()
        self.analysis_thread.start()

    def join(self):
        self.capture_thread.join()
        self.analysis_thread.join()

    def _guard(self, loop):
        """Błąd w wątku zatrzymuje wszystkie kamery. Bez tego analiza czekałaby bez końca na kolejną klatkę."""
        try:
            loop()
        except Exception as exc:  # noqa: BLE001 — zgłaszany w run_scenario
            if self.error is None:
                self.error = exc
            self.stop.set()
            with self._cond:
                self._cond.notify_all()

    def _capture_loop(self):
        period = 1.0 / CAMERA_FPS
        for idx, n in enumerate(self.frames):
            if self.stop.is_set():
                break
            target = self.t_start + idx * period
            now = time.perf_counter()
            if now < target:
                self.stop.wait(target - now)
            elif now - target > period:
                self.capture_late += 1       # opóźnienie odczytu z dysku — klatka przepada (jak zgubiona przez kamerę)
                continue
            try:
                image = self._load(n)
            except Exception as exc:
                raise RuntimeError(f"nie można wczytać klatki {n} ({self.condition})") from exc
            with self._cond:
                self._frame = (image, n, time.perf_counter())
                self._seq += 1
                self._cond.notify_all()
            self.captured += 1
        with self._cond:
            self._done = True
            self._cond.notify_all()

    def _analysis_loop(self):
        last_seq = 0
        while not self.stop.is_set():
            with self._cond:
                self._cond.wait_for(lambda: self.stop.is_set() or self._done or self._seq != last_seq, timeout=1.0)
                if self._seq == last_seq:
                    if self._done or self.stop.is_set():
                        break
                    continue
                image, n, captured_at = self._frame
                last_seq = self._seq

            started = time.perf_counter()
            analysis = self.pipeline.analyze(image, self.cam_id, time.monotonic())
            ended = time.perf_counter()
            self.analyses.append((n, analysis))
            self.records.append({
                "camera": self.cam_id, "sequence": self.seq.name, "frame": n,
                "t": round(started - self.t_start, 4),
                "latency_ms": round((ended - started) * 1000, 3),       # czas analyze() łącznie z czekaniem na blokadę
                "staleness_ms": round((started - captured_at) * 1000, 3),  # wiek klatki w chwili rozpoczęcia analizy
                "ai_active": int(analysis.ai_active), "motion": int(analysis.motion),
                "subjects": len(analysis.subjects), "faces": len(analysis.faces),
                "verdict": analysis.verdict.value, "target_status": self._target_status(n, analysis),
            })
            elapsed = ended - started
            if elapsed < self.min_interval:
                self.stop.wait(self.min_interval - elapsed)

    def _target_status(self, n: int, analysis: FrameAnalysis) -> str:
        gts = self.seq.gt.get(n)
        if not gts:
            return ""
        if not analysis.ai_active:
            return "idle"
        point = gts[0].eye_center
        for face in analysis.faces:
            if point and box_contains_point(face.box, point):
                return f"{face.status.value}:{face.name or ''}"
        return "missed"


class SystemMonitor:
    """Próbkuje CPU, RAM procesu i GPU co 0,5 s (psutil / pynvml — opcjonalne)."""

    def __init__(self):
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        try:
            import psutil
            self._ps = psutil
            self._proc = psutil.Process()
            psutil.cpu_percent(None)
        except Exception:  # noqa: BLE001
            self._ps = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nv = pynvml
            self._gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:  # noqa: BLE001
            self._nv = None

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join()

    def _loop(self):
        while not self._stop.wait(0.5):
            s = {"t": time.perf_counter()}
            if self._ps:
                s["cpu_percent"] = self._ps.cpu_percent(None)
                s["rss_mb"] = self._proc.memory_info().rss / 2**20
            if self._nv:
                u = self._nv.nvmlDeviceGetUtilizationRates(self._gpu)
                m = self._nv.nvmlDeviceGetMemoryInfo(self._gpu)
                s["gpu_percent"] = u.gpu
                s["gpu_mem_mb"] = m.used / 2**20
            self.samples.append(s)


# --------------------------------------------------------------------------------------------
# Decyzje dla przejść osób (jak w benchmarku jakości)
# --------------------------------------------------------------------------------------------
def pass_events(cam: SimCamera, household: set[str], base: dict) -> list[dict]:
    rows = []
    by_frame = sorted(cam.analyses, key=lambda x: x[0])
    for p in build_passes(cam.seq, cfg.PASS_GAP_FRAMES):
        if p.frames[0] > cam.frames[-1]:
            continue
        lo, hi = p.frames[0], p.frames[-1]
        items = [(n, a) for n, a in by_frame if lo <= n <= hi]
        tracker = IncidentEventTracker(cam.cam_id, grace_seconds=cfg.GRACE_SECONDS, max_event_seconds=cfg.MAX_EVENT_SECONDS,
                                       min_suspicious_frames=cfg.PROFILE.min_suspicious_frames,
                                       min_unknown_frames=cfg.PROFILE.min_unknown_frames,
                                       known_override_ratio=cfg.PROFILE.known_override_ratio)
        summaries, first = [], None
        for n, a in items:
            upd = tracker.update(a)
            if upd.summary is not None:
                summaries.append(upd.summary)
            if first is None and any(f.status is FaceStatus.KNOWN and f.name == p.person_id for f in a.faces):
                first = (n - lo) / CAMERA_FPS
        final = tracker.flush()
        if final is not None:
            summaries.append(final)
        reported = [s for s in summaries if s.should_report]
        is_hh = p.person_id in household
        alarm = int(bool(reported))
        rows.append({**base, "camera": cam.cam_id, "sequence": cam.seq.name, "pass": p.key, "person_id": p.person_id,
                     "household": int(is_hh), "frames": len(items), "alarm": alarm,
                     "reason": reported[0].reason.value if reported else "",
                     "correct": int(alarm == (0 if is_hh else 1)),
                     "first_recognition_s": "" if first is None else round(first, 3)})
    return rows


def _write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------------------------
def run_scenario(n_cams, condition, pipeline_factory, probe_seqs, run, household, max_fps, duration_s, base):
    pipeline = pipeline_factory()
    stop = threading.Event()
    cams = []
    for i in range(n_cams):
        seq = probe_seqs[(i + run) % len(probe_seqs)]
        cams.append(SimCamera(f"cam{i + 1}", seq, condition, pipeline, stop, max_fps, duration_s))
    monitor = SystemMonitor()
    monitor.start()
    t_start = time.perf_counter() + 0.5
    for c in cams:
        c.start(t_start)
    def status():
        return " · ".join(f"{c.cam_id}: {len(c.records)} kl." for c in cams)
    try:
        with Heartbeat(f"    {n_cams} kam. {condition}", status, total_s=duration_s):
            for c in cams:
                c.join()
    except KeyboardInterrupt:
        stop.set()
        raise
    finally:
        monitor.stop()

    failed = next((c for c in cams if c.error is not None), None)
    if failed is not None:      # niepełnych wyników nie zapisujemy (brak pliku .done = scenariusz do powtórzenia)
        raise RuntimeError(f"Test przerwany: {failed.cam_id} ({failed.seq.name}): {failed.error}") from failed.error

    frames, captures, events = [], [], []
    for c in cams:
        frames += [{**base, **r} for r in c.records]
        duration = len(c.frames) / CAMERA_FPS
        captures.append({**base, "camera": c.cam_id, "sequence": c.seq.name, "duration_s": round(duration, 2),
                         "captured": c.captured, "capture_late": c.capture_late, "analyzed": len(c.records)})
        events += pass_events(c, household, base)
    system = [{**base, **{k: (round(v - t_start, 3) if k == "t" else round(v, 2)) for k, v in s.items()}}
              for s in monitor.samples]
    return frames, captures, events, system


ENGINES = {"pytorch": "PyTorch (YOLO na GPU) + OpenCV (SFace na CPU) — jak w aplikacji",
           "onnx-gpu": "ONNX Runtime CUDA (YOLO i SFace w całości na GPU)"}


def load_models(engine: str, yolo_path: Path, night_path: Path | None, face_model: str):
    """Detektor i model twarzy dla wybranego silnika; wspólna blokada YOLO + DeepFace, jak w bootstrap.py."""
    lock = threading.Lock()
    if engine == "onnx-gpu":
        from onnx_gpu import OnnxGpuFaceEmbedder as Embedder, OnnxGpuYoloDetector as Detector
    else:
        Embedder, Detector = FaceEmbedder, YoloDetector
    detector = Detector(str(yolo_path), lock=lock, **cfg.detector_kwargs(night_path))
    detector.load()
    embedder = Embedder(face_model, cfg.DEEPFACE_BACKEND, lock=lock)
    embedder.load()
    return detector, embedder


def _check_engine(engine: str, face_models: list[str]) -> None:
    if engine != "onnx-gpu":
        return
    import onnx_gpu
    if face_models != [onnx_gpu.FACE_MODEL]:
        sys.exit(f"Silnik onnx-gpu obsługuje tylko model twarzy {onnx_gpu.FACE_MODEL}, a wybrano: {face_models}")
    onnx_gpu.check_environment()


def latest_base_run() -> Path | None:
    """Najnowszy ukończony test obciążenia w wersji PyTorch (część 1) na GPU."""
    for path in sorted(cfg.RESULTS_DIR.glob("load_*/meta.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        meta = json.loads(path.read_text(encoding="utf-8"))
        if (meta.get("finished") and meta.get("engine", "pytorch") == "pytorch" and meta.get("device") != "cpu"
                and meta["face_models"] == [cfg.DEFAULT_FACE_MODEL]):
            return path.parent
    return None


def _gpu_name() -> str:
    try:
        import torch
        return "GPU: " + torch.cuda.get_device_name(0) if torch.cuda.is_available() else "GPU: brak / wyłączone (CPU)"
    except Exception:  # noqa: BLE001
        return ""


def main(argv: list[str] | None = None) -> Path | None:
    """Zwraca folder wyników (None przy --report-only)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=cfg.DATASET_DIR)
    ap.add_argument("--cameras", nargs="+", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--scenario", choices=list(cfg.SCENARIOS), default=cfg.DEFAULT_SCENARIO,
                    help="z którego scenariusza brać nagrania kamer (domyślnie p1)")
    ap.add_argument("--yolo", nargs="+", default=None, help=f"modele YOLO (domyślnie model aplikacji: {cfg.DEFAULT_YOLO})")
    ap.add_argument("--night-yolo", default="auto",
                    help="model dla klatek nocnych, przełączany jak w aplikacji: auto = wersja -night modelu dziennego, "
                         "brak = w nocy ten sam model, albo nazwa, np. yolov8m-night")
    ap.add_argument("--face-models", nargs="+", default=None, help=f"modele twarzy (domyślnie {cfg.DEFAULT_FACE_MODEL})")
    ap.add_argument("--all-models", action="store_true", help="wszystkie YOLO × modele twarzy z aplikacji")
    ap.add_argument("--extra-face-models", action="store_true")
    ap.add_argument("--conditions", nargs="+", default=["day", "night"], choices=["day", "night"])
    ap.add_argument("--repeats", type=int, default=cfg.REPEATS)
    ap.add_argument("--max-fps", type=float, default=cfg.ANALYSIS_MAX_FPS, help="limit analizy na kamerę (jak w aplikacji)")
    ap.add_argument("--duration", type=float, default=None,
                    help="skróć odtwarzanie do N sekund na kamerę (domyślnie cała sekwencja, ok. 80 s)")
    ap.add_argument("--household", type=int, default=cfg.HOUSEHOLD_SIZE)
    ap.add_argument("--device", choices=["auto", "cpu"], default="auto",
                    help="cpu = wymuś procesor (pomiar szybkości bez karty graficznej)")
    ap.add_argument("--engine", choices=list(ENGINES), default="pytorch",
                    help="onnx-gpu = część 2: ustawienia i porównanie z ukończonym testem PyTorch (patrz --like)")
    ap.add_argument("--like", type=Path, default=None,
                    help="tylko onnx-gpu: folder testu PyTorch, z którego wziąć ustawienia (domyślnie najnowszy ukończony "
                         "na GPU z modelem twarzy aplikacji)")
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--report-only", type=Path, default=None)
    args = ap.parse_args(argv)
    cfg.apply_device(args.device)

    from load_report import build_engine_comparison, build_load_report

    def reports(folder: Path, meta: dict) -> None:
        print(f"\nRaport: {build_load_report(folder)}")
        if meta.get("like"):
            print(f"Porównanie z wersją PyTorch: {build_engine_comparison(cfg.RESULTS_DIR / meta['like'], folder)}")

    if args.report_only:
        reports(args.report_only, json.loads((args.report_only / "meta.json").read_text(encoding="utf-8")))
        return None

    yolo_all = cfg.available_yolo_models()
    if args.resume:
        out_dir = args.resume
        meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
        args.cameras, args.conditions, args.repeats = meta["cameras"], meta["conditions"], meta["repeats"]
        args.max_fps, args.duration, args.household = meta["max_fps"], meta["duration"], meta["household"]
        args.scenario = meta.get("scenario", cfg.DEFAULT_SCENARIO)
        cfg.apply_device(meta.get("device", "auto"))
        yolo_names, face_models = meta["yolo_models"], meta["face_models"]
        night_yolo = meta.get("night_yolo", {})          # starsze wyniki: bez modelu nocnego
        engine = meta.get("engine", "pytorch")
    else:
        engine = args.engine
        if args.like and engine == "pytorch":
            sys.exit("--like działa tylko z --engine onnx-gpu.")
        base_meta = None
        if engine == "onnx-gpu":
            if args.device == "cpu":
                sys.exit("--engine onnx-gpu wymaga karty graficznej (usuń --device cpu).")
            args.like = args.like or latest_base_run()
            if args.like is None or not (args.like / "meta.json").exists():
                sys.exit("Brak ukończonego testu PyTorch do porównania. Najpierw uruchom część 1 (python load_test.py).")
            args.like = args.like.resolve()
            base_meta = json.loads((args.like / "meta.json").read_text(encoding="utf-8"))
            if (not base_meta.get("finished") or base_meta.get("engine", "pytorch") != "pytorch"
                    or base_meta.get("device") == "cpu" or args.like.parent != cfg.RESULTS_DIR.resolve()):
                sys.exit(f"{args.like}: to nie jest ukończony test PyTorch na GPU z folderu results.")
            # te same ustawienia co w części 1 — różni się tylko silnik obliczeń
            args.cameras, args.conditions, args.repeats = base_meta["cameras"], base_meta["conditions"], base_meta["repeats"]
            args.max_fps, args.duration, args.household = base_meta["max_fps"], base_meta["duration"], base_meta["household"]
            args.scenario = base_meta.get("scenario", cfg.DEFAULT_SCENARIO)
        if base_meta is not None:
            yolo_names, face_models = base_meta["yolo_models"], base_meta["face_models"]
        elif args.all_models:
            yolo_names = list(yolo_all)
            face_models = list(cfg.APP_FACE_MODELS)
        else:
            yolo_names = args.yolo or [cfg.DEFAULT_YOLO if cfg.DEFAULT_YOLO in yolo_all else next(iter(yolo_all))]
            face_models = args.face_models or [cfg.DEFAULT_FACE_MODEL]
        if args.extra_face_models and base_meta is None:
            face_models += [m for m in cfg.EXTRA_FACE_MODELS if m not in face_models]
        night_yolo = (base_meta.get("night_yolo", {}) if base_meta is not None else
                      {y: cfg.resolve_night_yolo(y, args.night_yolo, yolo_all) for y in yolo_names})
        _check_engine(engine, face_models)
        out_dir = cfg.RESULTS_DIR / (args.out or "load_" + datetime.now().strftime("%Y-%m-%d_%H%M")
                                     + ("_cpu" if args.device == "cpu" else "") + ("_onnx_gpu" if engine == "onnx-gpu" else ""))
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = {"started": datetime.now().isoformat(timespec="seconds"), "cameras": args.cameras,
                "conditions": args.conditions, "repeats": args.repeats, "max_fps": args.max_fps,
                "duration": args.duration, "household": args.household, "yolo_models": yolo_names,
                "night_yolo": night_yolo, "engine": engine, "like": args.like.name if base_meta is not None else None,
                "face_models": face_models, "sensitivity": cfg.SENSITIVITY_LEVEL, "scenario": args.scenario, "device": args.device,
                "seeds": [cfg.BASE_SEED + r for r in range(1, args.repeats + 1)]}
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.resume:
        _check_engine(engine, face_models)
    bad = [y for y in [*yolo_names, *filter(None, night_yolo.values())] if y not in yolo_all]
    if bad:
        sys.exit(f"Nieznane modele YOLO: {bad}. Dostępne: {list(yolo_all)}")

    raw = out_dir / "raw"
    raw.mkdir(exist_ok=True)
    sequences, warnings = discover(args.dataset)
    for w in warnings:
        print(f"  uwaga: {w}")
    scenario = cfg.SCENARIOS[args.scenario]
    from runner import scenario_sequences
    probe_seqs = scenario_sequences(sequences, scenario, "probe")
    if not probe_seqs:
        sys.exit("Brak sekwencji testowych. Uruchom: python check_dataset.py")
    if max(args.cameras) > len(probe_seqs):
        print(f"  uwaga: kamer ({max(args.cameras)}) więcej niż sekwencji ({len(probe_seqs)}) — część się powtórzy")
    if "night" in args.conditions:
        used = {probe_seqs[(i + r) % len(probe_seqs)].name for r in range(1, args.repeats + 1) for i in range(max(args.cameras))}
        prepare_night_cache([s for s in probe_seqs if s.name in used])

    from runner import embed_gallery, enroll_crops, make_plan

    print(f"Wyniki: {out_dir}")
    print(f"Silnik: {ENGINES[engine]}" + (f" · ustawienia z: {meta['like']}" if meta.get("like") else ""))
    pairs = ", ".join(f"{y} (noc: {night_yolo.get(y) or y})" for y in yolo_names)
    print(f"Kamery: {args.cameras} · YOLO: {pairs} · twarze: {face_models} · warunki: {args.conditions} · "
          f"przebiegi: {args.repeats} · limit {args.max_fps:g} kl./s na kamerę")
    t0 = time.perf_counter()
    prog = Progress("  scenariusze testu obciążenia", len(yolo_names) * len(face_models) * args.repeats
                    * len(args.conditions) * len(args.cameras), every=0, stall=1e9)
    for yolo_name in yolo_names:
        for fm in face_models:
            say(f"YOLO {yolo_name} + {fm}: ładowanie modeli ...")
            night = night_yolo.get(yolo_name)
            detector, embedder = load_models(engine, yolo_all[yolo_name], yolo_all[night] if night else None, fm)
            for run in range(1, args.repeats + 1):
                seed = cfg.BASE_SEED + run
                plan = make_plan(sequences, run, seed, cfg.FRAME_STEP, args.household, None, scenario)
                gallery = {}
                for pid, crops in enroll_crops(plan, sequences, detector).items():
                    vec = embed_gallery(crops, embedder, cfg.USE_AUGMENTATION)
                    if vec is not None:
                        gallery[pid] = vec

                def factory():
                    return MonitoringPipeline(
                        detector, embedder, FaceMatcher(cfg.face_threshold(fm)), lambda: gallery,
                        min_face_size=cfg.MIN_FACE_SIZE, face_margin=cfg.FACE_CROP_MARGIN,
                        max_faces_per_frame=cfg.MAX_FACES_PER_FRAME, ai_hold_seconds=cfg.AI_HOLD_SECONDS,
                        motion_detector_factory=lambda: MotionDetector(cfg.MOTION_DIFF_THRESHOLD,
                                                                       cfg.PROFILE.motion_min_area_ratio))

                for condition in args.conditions:
                    for n in args.cameras:
                        tag = f"{condition}_{yolo_name.replace('/', '-')}_{fm}_run{run}_cams{n}"
                        if (raw / f"{tag}.done").exists():
                            print(f"  {tag}: już policzone — pomijam")
                            prog.step()
                            continue
                        say(f"  start {tag}" + (f" ({args.duration:.0f} s)" if args.duration else ""))
                        base = {"condition": condition, "yolo": yolo_name, "face_model": fm, "run": run,
                                "seed": seed, "cameras": n}
                        ts = time.perf_counter()
                        frames, captures, events, system = run_scenario(
                            n, condition, factory, probe_seqs, run, set(plan.household), args.max_fps, args.duration, base)
                        _write_csv(raw / f"frames_{tag}.csv", frames)
                        _write_csv(raw / f"capture_{tag}.csv", captures)
                        _write_csv(raw / f"events_{tag}.csv", events)
                        _write_csv(raw / f"system_{tag}.csv", system)
                        (raw / f"{tag}.done").write_text("ok", encoding="utf-8")
                        fps = np.mean([c["analyzed"] / c["duration_s"] for c in captures])
                        say(f"  {tag}: {fps:.1f} kl./s na kamerę ({time.perf_counter() - ts:.0f} s)")
                        prog.step()

    prog.close()
    meta["finished"] = datetime.now().isoformat(timespec="seconds")
    meta["duration_min"] = round((time.perf_counter() - t0) / 60, 1)
    meta["hardware"] = " · ".join([platform.platform(), platform.processor() or platform.machine(),
                                   f"{os.cpu_count()} wątków CPU", _gpu_name()])
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    reports(out_dir, meta)
    return out_dir


if __name__ == "__main__":
    main()
