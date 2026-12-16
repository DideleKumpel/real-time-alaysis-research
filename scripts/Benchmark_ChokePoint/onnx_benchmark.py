"""Benchmark czasowy: modele w wersji bazowej vs wyeksportowane do ONNX.

YOLO (ultralytics):     .pt na GPU / .pt na CPU / .onnx na GPU (CUDA) / .onnx na CPU [/ .onnx FP16 na GPU]
SFace (model aplikacji): OpenCV DNN na CPU (tak liczy aplikacja) / ten sam plik .onnx w ONNX Runtime na CPU i GPU (CUDA)
DeepFace (TensorFlow):  Keras na CPU / .onnx na CPU / .onnx na GPU (CUDA)

Dla modeli twarzy podmieniamy tylko `forward` modelu na sesję ONNX Runtime, a całe przygotowanie obrazu
robi nadal DeepFace.represent. Porównanie jest więc uczciwe: ten sam wycinek, to samo przetwarzanie,
inny silnik obliczeń. Mierzymy też zgodność wyników (IoU ramek YOLO, podobieństwo kosinusowe embeddingów).
SFace jest już plikiem .onnx (DeepFace liczy go przez OpenCV), więc nie ma eksportu — zmienia się tylko silnik.

    pip install onnx onnxruntime-gpu               # (nie instaluj jednocześnie onnxruntime i onnxruntime-gpu)
    pip install tf2onnx --no-deps                  # --no-deps: nie cofa wersji protobuf, której używa TensorFlow
    python onnx_benchmark.py                       # 8 YOLO: 4 bazowe + 4 nocne, SFace (model aplikacji)
    python onnx_benchmark.py --face-models SFace Facenet512 Facenet ArcFace VGG-Face GhostFaceNet --fp16
    python onnx_benchmark.py --frames 300 --repeats 3

Wyniki: results/onnx_<data>/ONNX_RAPORT.md + tables/*.csv + charts/*.png
Eksportowane pliki trafiają do cache/onnx/ (folder models/ nie jest zmieniany).
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import bench_config as cfg  # noqa: E402
from progress import stamp, track  # noqa: E402
from chokepoint import discover, read_image  # noqa: E402

CACHE = cfg.BENCH_DIR / "cache" / "onnx"
FACE_KERAS = ("Facenet512", "Facenet", "ArcFace", "VGG-Face", "GhostFaceNet")
FACE_OPENCV = ("SFace",)                       # już plik .onnx, DeepFace liczy go przez OpenCV DNN
FACE_SUPPORTED = FACE_OPENCV + FACE_KERAS
BASE_FACE_ENGINE = {"SFace": "OpenCV DNN"}      # pozostałe: TensorFlow/Keras


# --------------------------------------------------------------------------------------------
def sample_frames(sequences, n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    probe = [s for s in sequences.values() if s.session in cfg.SCENARIOS[cfg.DEFAULT_SCENARIO].probe_sessions
             and s.portal == "P1"] or list(sequences.values())
    pool = [(s, k) for s in probe for k in s.gt]
    idx = rng.choice(len(pool), min(n, len(pool)), replace=False)
    return [read_image(pool[i][0].frame_files[pool[i][1]]) for i in idx]


def timed(fn, items, warmup: int = 5, label: str = "      pomiar"):
    for x in items[:warmup]:
        fn(x)
    out, times = [], []
    for x in track(items, label):
        t = time.perf_counter()
        out.append(fn(x))
        times.append((time.perf_counter() - t) * 1000)
    return out, np.array(times)


def stats(times: np.ndarray) -> dict:
    return {"ms_mean": float(times.mean()), "ms_p50": float(np.percentile(times, 50)),
            "ms_p95": float(np.percentile(times, 95)), "fps": float(1000 / times.mean())}


def ort_providers():
    try:
        import onnxruntime as ort
        return ort.get_available_providers()
    except Exception:  # noqa: BLE001
        return []


# --------------------------------------------------------------------------------------------
# YOLO
# --------------------------------------------------------------------------------------------
def yolo_export(name: str, pt_path: Path, half: bool = False) -> tuple[Path, float]:
    from ultralytics import YOLO

    digest = hashlib.md5(pt_path.read_bytes()).hexdigest()[:10]   # po podmianie wag (np. V1 → V2) nowy eksport
    work = CACHE / "yolo" / f"{name}_{digest}"
    work.mkdir(parents=True, exist_ok=True)
    pt_copy = work / "best.pt"
    if not pt_copy.exists():
        shutil.copy2(pt_path, pt_copy)
    target = work / ("best_fp16.onnx" if half else "best.onnx")
    if target.exists():
        return target, 0.0
    model = YOLO(str(pt_copy))
    imgsz = model.overrides.get("imgsz", 640)
    t = time.perf_counter()
    out = model.export(format="onnx", imgsz=imgsz, half=half, device=0 if half else "cpu", simplify=True, verbose=False)
    elapsed = time.perf_counter() - t
    Path(out).replace(target)
    return target, elapsed


def yolo_detections(result):
    b = result.boxes
    return [(int(c), tuple(map(float, xyxy))) for c, xyxy in zip(b.cls.tolist(), b.xyxy.tolist())]


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def agreement(base, other):
    """Ile ramek bazowych ma odpowiednik (ta sama klasa, IoU ≥ 0,5) i średnie IoU dopasowań."""
    matched, ious, total = 0, [], 0
    for b_frame, o_frame in zip(base, other):
        used = set()
        for cls, box in b_frame:
            total += 1
            best, bi = 0.0, None
            for j, (c2, box2) in enumerate(o_frame):
                if c2 == cls and j not in used:
                    v = _iou(box, box2)
                    if v > best:
                        best, bi = v, j
            if bi is not None and best >= 0.5:
                matched += 1
                used.add(bi)
                ious.append(best)
    return (matched / total if total else 1.0), (float(np.mean(ious)) if ious else float("nan"))


def bench_yolo(name, pt_path, frames, args, gpu_ok, log):
    from ultralytics import YOLO

    rows = []
    variants = [("PyTorch .pt", "cuda", None), ("PyTorch .pt", "cpu", None)]
    onnx_path, exp_s = yolo_export(name, pt_path)
    variants += [("ONNX", "cuda", onnx_path), ("ONNX", "cpu", onnx_path)]
    if args.fp16 and gpu_ok:
        try:
            p16, _ = yolo_export(name, pt_path, half=True)
            variants.append(("ONNX FP16", "cuda", p16))
        except Exception as exc:  # noqa: BLE001
            log(f"    FP16 eksport nieudany: {exc}")

    conf = cfg.YOLO_CONFIDENCE
    base_dets = None
    for engine, device, path in variants:
        if device == "cuda" and not gpu_ok:
            continue
        if path and device == "cuda" and "CUDAExecutionProvider" not in ort_providers():
            log(f"    {engine} cuda: brak CUDAExecutionProvider (zainstaluj onnxruntime-gpu) — pomijam, inaczej liczyłoby na CPU")
            continue
        try:
            model = YOLO(str(path or pt_path), task="detect")
            dev = 0 if device == "cuda" else "cpu"
            imgsz = YOLO(str(pt_path)).overrides.get("imgsz", 640)
            run = lambda img: model(img, conf=conf, device=dev, imgsz=imgsz, verbose=False)[0]  # noqa: E731
            for rep in range(1, args.repeats + 1):
                results, times = timed(run, frames)
                dets = [yolo_detections(r) for r in results]
                if base_dets is None:
                    base_dets = dets
                match, miou = agreement(base_dets, dets)
                sp = pd.DataFrame([r.speed for r in results]).mean()
                rows.append({"component": "YOLO", "model": name, "engine": engine, "device": device, "repeat": rep,
                             **stats(times), "preprocess_ms": sp.get("preprocess"), "inference_ms": sp.get("inference"),
                             "postprocess_ms": sp.get("postprocess"), "agreement": match, "mean_iou": miou,
                             "file_mb": (Path(path) if path else pt_path).stat().st_size / 2**20,
                             "export_s": exp_s if path == onnx_path else None})
            log(f"    {engine:<11} {device:<4} {rows[-1]['ms_mean']:7.1f} ms/kl. · zgodność ramek {rows[-1]['agreement'] * 100:5.1f}%")
            del model
        except Exception as exc:  # noqa: BLE001
            log(f"    {engine} {device}: BŁĄD {exc}")
    return rows


# --------------------------------------------------------------------------------------------
# DeepFace
# --------------------------------------------------------------------------------------------
def face_crops(frames, detector, n):
    from ai.types import crop_box
    crops = []
    for img in frames:
        _, heads = detector.detect(img)
        for h in heads[:1]:
            c = crop_box(img, h.box, cfg.FACE_CROP_MARGIN)
            if c.size and min(c.shape[:2]) >= cfg.MIN_FACE_SIZE:
                crops.append(c.copy())
        if len(crops) >= n:
            break
    return crops


def deepface_client(name):
    from deepface import DeepFace
    try:
        from deepface.modules import modeling
        return modeling.build_model(task="facial_recognition", model_name=name)
    except Exception:  # noqa: BLE001  (starsze API)
        return DeepFace.build_model(name)


def face_export(name: str) -> tuple[Path, float]:
    target = CACHE / "deepface" / f"{name}.onnx"
    if target.exists():
        return target, 0.0
    target.parent.mkdir(parents=True, exist_ok=True)
    import tensorflow as tf
    import tf2onnx

    keras_model = deepface_client(name).model
    spec = (tf.TensorSpec((None, *keras_model.input_shape[1:]), tf.float32, name="input"),)
    t = time.perf_counter()
    try:
        tf2onnx.convert.from_keras(keras_model, input_signature=spec, opset=17, output_path=str(target))
    except Exception:  # noqa: BLE001  (nowsze TF/Keras: eksport przez tf.function)
        fn = tf.function(lambda x: keras_model(x, training=False))
        tf2onnx.convert.from_function(fn, input_signature=spec, opset=17, output_path=str(target))
    return target, time.perf_counter() - t


class OnnxForward:
    """Podmienia client.forward — DeepFace robi resztę (przygotowanie obrazu) bez zmian."""

    def __init__(self, client, onnx_path: Path, provider: str):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        self.sess = ort.InferenceSession(str(onnx_path), opts, providers=[provider, "CPUExecutionProvider"])
        self.input = self.sess.get_inputs()[0].name
        self.client = client
        self.original = client.forward
        self.active_provider = self.sess.get_providers()[0]

    def __call__(self, img):
        x = np.asarray(img, dtype=np.float32)
        if x.ndim == 3:
            x = x[None]
        out = self.sess.run(None, {self.input: x})[0]
        return out[0].tolist() if out.shape[0] == 1 else out.tolist()

    def __enter__(self):
        self.client.forward = self
        return self

    def __exit__(self, *exc):
        self.client.forward = self.original


def sface_onnx_path() -> Path:
    """Plik .onnx SFace, którego używa DeepFace (pobierany przy pierwszym użyciu)."""
    from deepface.commons import weight_utils
    from deepface.models.facial_recognition.SFace import WEIGHTS_URL

    return Path(weight_utils.download_weights_if_necessary(file_name=Path(WEIGHTS_URL).name, source_url=WEIGHTS_URL))


class SFaceOnnxForward(OnnxForward):
    """SFace w ONNX Runtime: przygotowanie wejścia jak FaceRecognizerSF.feature w OpenCV (tak samo jak onnx_gpu.py)."""

    def __call__(self, img):
        x = np.asarray(img, dtype=np.float32)
        if x.ndim == 3:
            x = x[None]
        blob = (x * 255).astype(np.uint8)[..., ::-1].transpose(0, 3, 1, 2).astype(np.float32)
        out = np.concatenate([self.sess.run(None, {self.input: np.ascontiguousarray(blob[i:i + 1])})[0]
                              for i in range(len(blob))])
        return out[0].tolist() if out.shape[0] == 1 else out.tolist()


def _cos(a, b):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def bench_face(name, crops, args, gpu_ok, log):
    from ai.face_embedder import FaceEmbedder

    rows = []
    emb = FaceEmbedder(name, cfg.DEEPFACE_BACKEND)
    emb.load()
    client = deepface_client(name)

    # czas samego modelu (forward) vs całego represent — pokazuje narzut DeepFace
    fwd_times = []
    orig = client.forward

    def spy(img):
        t = time.perf_counter()
        r = orig(img)
        fwd_times.append((time.perf_counter() - t) * 1000)
        return r

    for rep in range(1, args.repeats + 1):
        fwd_times.clear()
        client.forward = spy
        try:
            base, times = timed(emb.embed, crops)
        finally:
            client.forward = orig
        fwd = np.array(fwd_times[-len(crops):]) if fwd_times else np.array([np.nan])
        rows.append({"component": "DeepFace", "model": name, "engine": BASE_FACE_ENGINE.get(name, "TensorFlow/Keras"),
                     "device": "cpu", "repeat": rep, **stats(times), "inference_ms": float(np.nanmean(fwd)),
                     "preprocess_ms": float(times.mean() - np.nanmean(fwd)), "agreement": 1.0})
    log(f"    {BASE_FACE_ENGINE.get(name, 'Keras'):<14} cpu  {rows[-1]['ms_mean']:7.1f} ms/twarz "
        f"(sam model {rows[-1]['inference_ms']:.1f} ms)")
    base_vecs = base

    if name not in FACE_SUPPORTED:
        log("    (brak wersji ONNX — nieznany model)")
        return rows
    forward_cls = SFaceOnnxForward if name in FACE_OPENCV else OnnxForward
    try:
        onnx_path, exp_s = (sface_onnx_path(), None) if name in FACE_OPENCV else face_export(name)
    except Exception as exc:  # noqa: BLE001
        log(f"    eksport ONNX nieudany: {exc}")
        rows.append({"component": "DeepFace", "model": name, "engine": "ONNX", "device": "-", "error": str(exc)})
        return rows

    for provider, device in (("CUDAExecutionProvider", "cuda"), ("CPUExecutionProvider", "cpu")):
        if device == "cuda" and (not gpu_ok or provider not in ort_providers()):
            log("    ONNX cuda: brak CUDAExecutionProvider (zainstaluj onnxruntime-gpu)")
            continue
        try:
            with forward_cls(client, onnx_path, provider) as fw:
                if device == "cuda" and fw.active_provider != provider:
                    log(f"    ONNX cuda: sesja spadła do {fw.active_provider} — GPU nieobsługiwane przez tę wersję onnxruntime")
                    continue
                for rep in range(1, args.repeats + 1):
                    t_inf = []

                    def spy2(img, _fw=fw):
                        t = time.perf_counter()
                        r = _fw(img)
                        t_inf.append((time.perf_counter() - t) * 1000)
                        return r

                    client.forward = spy2
                    vecs, times = timed(emb.embed, crops)
                    client.forward = fw
                    cos = [_cos(a, b) for a, b in zip(base_vecs, vecs) if a is not None and b is not None]
                    rows.append({"component": "DeepFace", "model": name, "engine": "ONNX", "device": device,
                                 "repeat": rep, **stats(times), "inference_ms": float(np.mean(t_inf[-len(crops):])),
                                 "preprocess_ms": float(times.mean() - np.mean(t_inf[-len(crops):])),
                                 "agreement": float(np.mean(cos)) if cos else float("nan"),
                                 "min_cosine": float(np.min(cos)) if cos else float("nan"),
                                 "file_mb": onnx_path.stat().st_size / 2**20, "export_s": exp_s})
            log(f"    ONNX          {device:<4} {rows[-1]['ms_mean']:7.1f} ms/twarz (sam model {rows[-1]['inference_ms']:.1f} ms) "
                f"· podobieństwo do wersji bazowej {rows[-1]['agreement']:.5f}")
        except Exception as exc:  # noqa: BLE001
            log(f"    ONNX {device}: BŁĄD {exc}")
            client.forward = orig
    return rows


# --------------------------------------------------------------------------------------------
# Raport
# --------------------------------------------------------------------------------------------
def build_onnx_report(out_dir: Path, faces_per_frame: float) -> Path:
    from report import COND_COLOR, INK2, SERIES, SURFACE, _save, plt  # noqa: F401

    df = pd.read_csv(out_dir / "tables" / "onnx_runs.csv")
    df = df[df["ms_mean"].notna()]
    keys = ["component", "model", "engine", "device"]
    num = [c for c in ("ms_mean", "ms_p95", "fps", "inference_ms", "preprocess_ms", "agreement", "mean_iou",
                       "min_cosine", "file_mb", "export_s") if c in df]
    agg = df.groupby(keys)[num].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()
    speedups = []
    for _, r in agg.iterrows():
        be, bd = (("PyTorch .pt", "cuda") if r.component == "YOLO"
                  else (BASE_FACE_ENGINE.get(r.model, "TensorFlow/Keras"), "cpu"))
        b = agg[(agg.component == r.component) & (agg.model == r.model) & (agg.engine == be) & (agg.device == bd)]
        if b.empty and r.component == "YOLO":
            b = agg[(agg.component == "YOLO") & (agg.model == r.model) & (agg.engine == be)]
        speedups.append(float(b.ms_mean_mean.iloc[0] / r.ms_mean_mean) if not b.empty else np.nan)
    agg["speedup_vs_base"] = speedups
    agg.to_csv(out_dir / "tables" / "onnx_summary.csv", index=False)

    charts = out_dir / "charts"
    charts.mkdir(exist_ok=True)
    for comp, unit in (("YOLO", "ms / klatkę"), ("DeepFace", "ms / twarz")):
        d = agg[agg.component == comp]
        if d.empty:
            continue
        models = list(dict.fromkeys(d.model))
        variants = list(dict.fromkeys(zip(d.engine, d.device)))
        fig, ax = plt.subplots(figsize=(max(8, 1.6 * len(models) + 3), 4.6))
        w = 0.8 / len(variants)
        for i, (eng, dev) in enumerate(variants):
            dv = d[(d.engine == eng) & (d.device == dev)].set_index("model").reindex(models)
            ax.bar(np.arange(len(models)) + (i - (len(variants) - 1) / 2) * w, dv.ms_mean_mean, w * 0.92,
                   yerr=dv.ms_mean_std.fillna(0), capsize=3, color=SERIES[i % len(SERIES)],
                   label=f"{eng} · {'GPU' if dev == 'cuda' else 'CPU'}", error_kw={"ecolor": INK2})
        ax.set_xticks(range(len(models)), models)
        ax.set_ylabel(unit)
        ax.set_title(f"{comp}: czas wersji bazowej i ONNX (mniej = szybciej)")
        ax.legend(fontsize=8)
        _save(fig, charts / f"O_{comp.lower()}_ms.png")

    # szacunek całego pipeline'u: YOLO + twarze_na_klatkę × embedding
    yolo = agg[agg.component == "YOLO"]
    face = agg[agg.component == "DeepFace"]
    combos = []
    for _, y in yolo.iterrows():
        for _, f in face.iterrows():
            ms = y.ms_mean_mean + faces_per_frame * f.ms_mean_mean
            combos.append({"yolo": y.model, "yolo_engine": f"{y.engine} {y.device}", "face": f.model,
                           "face_engine": f"{f.engine} {f.device}", "pipeline_ms": ms, "fps": 1000 / ms,
                           "cameras_at_10fps": int((1000 / ms) // cfg.ANALYSIS_MAX_FPS)})
    combos = pd.DataFrame(combos)
    combos.to_csv(out_dir / "tables" / "pipeline_estimate.csv", index=False)

    lines = ["# Benchmark czasowy: wersje bazowe vs ONNX", "",
             f"Sprzęt: {json.loads((out_dir / 'meta.json').read_text(encoding='utf-8')).get('hardware', '')}", "",
             "| Komponent | Model | Silnik | Urządzenie | ms (średnia ± odch.) | p95 ms | sam model ms | przyspieszenie vs baza | zgodność wyników |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, r in agg.sort_values(["component", "model", "ms_mean_mean"]).iterrows():
        agree = (f"{r.agreement_mean * 100:.1f}% ramek, IoU {r.mean_iou_mean:.3f}" if r.component == "YOLO" and "mean_iou_mean" in r
                 else f"cos {r.agreement_mean:.5f}")
        lines.append(f"| {r.component} | {r.model} | {r.engine} | {'GPU' if r.device == 'cuda' else 'CPU'} | "
                     f"{r.ms_mean_mean:.1f} ± {0 if pd.isna(r.ms_mean_std) else r.ms_mean_std:.1f} | {r.ms_p95_mean:.1f} | "
                     f"{'' if pd.isna(r.get('inference_ms_mean')) else f'{r.inference_ms_mean:.1f}'} | "
                     f"×{r.speedup_vs_base:.2f} | {agree} |")
    if not combos.empty:
        best = combos.sort_values("pipeline_ms").groupby(["yolo", "face"]).head(1)
        app_face = combos.apply(lambda c: c.face_engine == f"{BASE_FACE_ENGINE.get(c.face, 'TensorFlow/Keras')} cpu", axis=1)
        app = combos[combos.yolo_engine.str.startswith("PyTorch .pt cuda") & app_face]
        lines += ["", f"## Cały pipeline (szacunek: YOLO + {faces_per_frame:.1f} twarzy/kl. × embedding)", "",
                  "| YOLO | Model twarzy | wersja jak w aplikacji: FPS (kamer przy 10 kl./s) | najszybsza wersja | FPS (kamer) |",
                  "|---|---|---|---|---|"]
        for _, b in best.iterrows():
            a = app[(app.yolo == b.yolo) & (app.face == b.face)]
            a_txt = f"{a.fps.iloc[0]:.1f} ({a.cameras_at_10fps.iloc[0]})" if len(a) else "–"
            lines.append(f"| {b.yolo} | {b.face} | {a_txt} | {b.yolo_engine} + {b.face_engine} | {b.fps:.1f} ({b.cameras_at_10fps}) |")
    lines += ["", "![YOLO](charts/O_yolo_ms.png)", "![DeepFace](charts/O_deepface_ms.png)", "",
              "- **Zgodność YOLO**: odsetek ramek z wersji bazowej, które mają odpowiednik w danej wersji (ta sama klasa, IoU ≥ 0,5). "
              "ONNX ma stały rozmiar wejścia (kwadrat), a .pt skaluje prostokątnie, więc drobne różnice ramek są normalne.",
              "- **Zgodność modeli twarzy**: średnie podobieństwo kosinusowe embeddingu ONNX do embeddingu z wersji bazowej "
              "(SFace: OpenCV DNN, pozostałe: Keras; 1,0 = identyczne).",
              "- **Wersja jak w aplikacji**: YOLO `.pt` na GPU + SFace przez OpenCV na CPU.",
              "- **sam model** = czas samego `forward`; reszta to przygotowanie obrazu w DeepFace / ultralytics."]
    path = out_dir / "ONNX_RAPORT.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# --------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=cfg.DATASET_DIR)
    ap.add_argument("--yolo", nargs="+", default=list(cfg.PRESELECTED_YOLO))
    ap.add_argument("--face-models", nargs="+", default=[m for m in cfg.APP_FACE_MODELS if m in FACE_SUPPORTED])
    ap.add_argument("--frames", type=int, default=200, help="klatek do pomiaru YOLO (twarzy: tyle samo wycinków)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--fp16", action="store_true", help="dodatkowo YOLO ONNX FP16 na GPU")
    ap.add_argument("--report-only", type=Path, default=None)
    args = ap.parse_args()

    if args.report_only:
        meta = json.loads((args.report_only / "meta.json").read_text(encoding="utf-8"))
        print(build_onnx_report(args.report_only, meta.get("faces_per_frame", 0.8)))
        return

    out_dir = cfg.RESULTS_DIR / ("onnx_" + datetime.now().strftime("%Y-%m-%d_%H%M"))
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(msg):
        print(f"[{stamp()}] {msg}", flush=True)
        log_lines.append(msg)

    try:
        import torch
        gpu_ok = torch.cuda.is_available()
        gpu = torch.cuda.get_device_name(0) if gpu_ok else "brak"
    except Exception:  # noqa: BLE001
        gpu_ok, gpu = False, "brak"
    log(f"GPU (PyTorch): {gpu} · ONNX Runtime providers: {ort_providers() or 'onnxruntime niezainstalowany'}")

    sequences, _ = discover(args.dataset)
    frames = sample_frames(sequences, args.frames)
    yolo_all = cfg.available_yolo_models()
    rows = []
    for name in args.yolo:
        if name not in yolo_all:
            log(f"YOLO {name}: brak modelu — pomijam")
            continue
        log(f"YOLO {name}")
        rows += bench_yolo(name, yolo_all[name], frames, args, gpu_ok, log)
        pd.DataFrame(rows).to_csv(out_dir / "tables" / "onnx_runs.csv", index=False)

    from ai.yolo_detector import YoloDetector
    det = YoloDetector(str(yolo_all.get(cfg.DEFAULT_YOLO, next(iter(yolo_all.values())))), confidence=cfg.YOLO_CONFIDENCE)
    det.load()
    crops = face_crops(frames, det, args.frames)
    faces_per_frame = np.mean([sum(1 for h in det.detect(f)[1][: cfg.MAX_FACES_PER_FRAME]) for f in frames[:50]])
    log(f"Wycinków twarzy do pomiaru: {len(crops)} · głów na klatkę: {faces_per_frame:.2f}")
    for name in args.face_models:
        log(f"DeepFace {name}")
        try:
            rows += bench_face(name, crops, args, gpu_ok, log)
        except Exception:  # noqa: BLE001
            log(traceback.format_exc())
        pd.DataFrame(rows).to_csv(out_dir / "tables" / "onnx_runs.csv", index=False)

    meta = {"finished": datetime.now().isoformat(timespec="seconds"), "frames": len(frames), "crops": len(crops),
            "faces_per_frame": float(faces_per_frame), "repeats": args.repeats,
            "hardware": f"{platform.platform()} · {platform.processor()} · {os.cpu_count()} wątków CPU · GPU: {gpu}",
            "onnxruntime_providers": ort_providers()}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    print(f"\nRaport: {build_onnx_report(out_dir, faces_per_frame)}")


if __name__ == "__main__":
    main()
