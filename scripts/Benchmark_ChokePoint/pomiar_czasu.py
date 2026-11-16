"""Krótki pomiar czasu klatki (YOLO, DeepFace, wczytanie + symulacja warunków) i szacunek,
ile potrwa pełny benchmark i testy scenariuszowe — bez uruchamiania ich.

    python pomiar_czasu.py                                  # GPU (jeśli jest) i CPU, 4 modele YOLO
    python pomiar_czasu.py --device cpu --frames 30
    python pomiar_czasu.py --yolo yolov8m yolo26s --face-models Facenet512

CPU jest mierzony w osobnym procesie z CUDA_VISIBLE_DEVICES=-1 (YOLO na procesorze).
DeepFace (TensorFlow na Windows) zawsze liczy na CPU.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_YOLO = ["yolov8m", "yolo26m", "yolov10m", "yolo26s"]
BENCH_DIR = Path(__file__).resolve().parent


def measure(args) -> dict:
    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import numpy as np
    import torch

    import bench_config as cfg
    from chokepoint import discover, read_image
    from lighting import ALL_CONDITIONS, apply_condition
    from ai.face_embedder import FaceEmbedder
    from ai.types import crop_box
    from ai.yolo_detector import YoloDetector

    rng = np.random.default_rng(0)
    seqs, _ = discover(cfg.DATASET_DIR, groups=("P2E",), sessions=("S2",))
    crowd, _ = discover(cfg.DATASET_DIR, groups=("P2E",), sessions=("S5",), require_gt=False)
    single = [(s, n) for s in seqs.values() for n in s.gt if n in s.frame_files]
    many = [(s, n) for s in crowd.values() for n in s.frame_files if n > 100]
    pick = lambda items: [items[i] for i in rng.choice(len(items), size=min(args.frames, len(items)), replace=False)]
    sets = {"pojedynczo": [read_image(s.frame_files[n]) for s, n in pick(single)],
            "tlum": [read_image(s.frame_files[n]) for s, n in pick(many)]}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = {"device": device, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "",
           "torch": torch.__version__, "yolo": {}, "embed_ms": {}, "load_ms": {}}

    # wczytanie klatki + symulacja warunków (CPU, niezależne od modelu)
    s, n = single[0]
    for cond in ALL_CONDITIONS:
        t0 = time.perf_counter()
        for i in range(10):
            apply_condition(cond, read_image(s.frame_files[n]), seed=i)
        out["load_ms"][cond] = (time.perf_counter() - t0) * 100.0

    yolo_all = cfg.available_yolo_models()
    crops = []
    for name in args.yolo:
        det = YoloDetector(str(yolo_all[name]), confidence=cfg.YOLO_CONFIDENCE)
        det.load()
        res = {}
        for set_name, frames in sets.items():
            for f in frames[:3]:
                det.detect(f)                       # rozgrzewka
            if device == "cuda":
                torch.cuda.synchronize()
            ms, readable = [], []
            for f in frames:
                t0 = time.perf_counter()
                _, heads = det.detect(f)
                ms.append((time.perf_counter() - t0) * 1000.0)
                ok = 0
                for h in heads[:cfg.MAX_FACES_PER_FRAME]:
                    c = crop_box(f, h.box, cfg.FACE_CROP_MARGIN)
                    if c.size and min(c.shape[:2]) >= cfg.MIN_FACE_SIZE:
                        ok += 1
                        if len(crops) < 40:
                            crops.append(c.copy())
                readable.append(ok)
            res[set_name] = {"yolo_ms": float(np.mean(ms)), "yolo_ms_p95": float(np.percentile(ms, 95)),
                             "faces_per_frame": float(np.mean(readable))}
        out["yolo"][name] = res
        print(f"  {name:<10} " + " · ".join(f"{k}: {v['yolo_ms']:.1f} ms, {v['faces_per_frame']:.2f} twarzy/kl."
                                           for k, v in res.items()), flush=True)
        del det

    for fm in args.face_models:
        emb = FaceEmbedder(fm, cfg.DEEPFACE_BACKEND)
        emb.load()
        for c in crops[:3]:
            emb.embed(c)
        t0 = time.perf_counter()
        for c in crops:
            emb.embed(c)
        out["embed_ms"][fm] = (time.perf_counter() - t0) * 1000.0 / max(1, len(crops))
        print(f"  {fm}: {out['embed_ms'][fm]:.1f} ms / twarz", flush=True)
    return out


# --------------------------------------------------------------------------------------------
def estimate(m: dict, n_yolo: int, repeats: int = 3, frame_step: int = 6) -> dict[str, float]:
    """Szacunek w godzinach. Liczby klatek dla frame_step 6 (z check_dataset / run_scenarios --check)."""
    import bench_config as cfg
    from chokepoint import build_passes, discover

    def frames(group, sessions):
        seqs, _ = discover(cfg.DATASET_DIR, groups=(group,), sessions=sessions)
        probe = sum(len(p.frames[::frame_step]) for s in seqs.values() for p in build_passes(s, cfg.PASS_GAP_FRAMES))
        bg = sum(min(cfg.BACKGROUND_FRAMES_PER_SEQUENCE, len(s.background_frames)) for s in seqs.values())
        return probe, bg

    yolo = list(m["yolo"].values())
    y_single = sum(v["pojedynczo"]["yolo_ms"] for v in yolo) / len(yolo)
    y_crowd = sum(v["tlum"]["yolo_ms"] for v in yolo) / len(yolo)
    f_single = sum(v["pojedynczo"]["faces_per_frame"] for v in yolo) / len(yolo)
    f_crowd = sum(v["tlum"]["faces_per_frame"] for v in yolo) / len(yolo)
    emb = sum(m["embed_ms"].values())               # wszystkie modele twarzy na każdej klatce
    load = m["load_ms"]

    def cost(frames_n, bg_n, conds, y, faces):
        per = 0.0
        for c in conds:
            per += frames_n * (y + load[c] + faces * emb) + bg_n * (y + load[c])
        return per

    gallery = 25 * 6 * (y_single + 7 * emb) * 1.5     # rejestracja: ~25 osób × 6 zdjęć × 7 wariantów (+ odrzucone kandydatki)
    p1, p1bg = frames("P1E", ("S2", "S3", "S4"))
    p2, p2bg = frames("P2E", ("S2", "S3", "S4"))
    s2, _ = frames("P2E", ("S2",))
    s5 = sum(len(range(0, 806, frame_step)) for _ in range(3))
    h = lambda ms: ms / 1000 / 3600 * repeats * n_yolo
    indoor = h(cost(p2, p2bg, ["day"], y_single, f_single) + gallery)
    outdoor = h(cost(p2, p2bg, ["sun", "backlight", "overcast", "dusk"], y_single, f_single))
    night = h(cost(p2, p2bg, ["night"], y_single, f_single))
    crowd = h(cost(s5, 0, ["day"], y_crowd, f_crowd) + cost(s2, 0, ["day"], y_single, f_single) + gallery * 29 / 25)
    main = h(cost(p1, p1bg, ["day", "night"], y_single, f_single) + gallery)
    return {"wnetrze (P2E, oryginal)": indoor, "zewnatrz (4 warunki)": outdoor, "noc (P2E)": night,
            "tlum (P2E_S5 + S2)": crowd, "glowny benchmark P1E (dzien+noc)": main}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yolo", nargs="+", default=DEFAULT_YOLO)
    ap.add_argument("--face-models", nargs="+", default=["Facenet512", "Facenet"])
    ap.add_argument("--frames", type=int, default=40, help="klatek na zestaw (pojedynczo / tłum)")
    ap.add_argument("--device", choices=["both", "gpu", "cpu"], default="both")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--json-out", type=Path, help=argparse.SUPPRESS)
    args = ap.parse_args()
    sys.path.insert(0, str(BENCH_DIR))

    if args.worker:
        args.json_out.write_text(json.dumps(measure(args), indent=2), encoding="utf-8")
        return

    results = {}
    for dev in (["gpu", "cpu"] if args.device == "both" else [args.device]):
        print(f"\n=== Pomiar: {dev.upper()} ===", flush=True)
        env = dict(os.environ)
        if dev == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = "-1"   # pusty string na Windows nie ukrywa karty
        out = BENCH_DIR / f"pomiar_{dev}.json"
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--json-out", str(out), "--frames", str(args.frames),
               "--yolo", *args.yolo, "--face-models", *args.face_models]
        subprocess.run(cmd, env=env, check=True, cwd=BENCH_DIR)
        results[dev] = json.loads(out.read_text(encoding="utf-8"))
        if dev == "gpu" and results[dev]["device"] != "cuda":
            print("  UWAGA: PyTorch nie widzi CUDA — pomiar „GPU” był na CPU.")

    print("\n=== Szacunek czasu (3 przebiegi, co 6. klatka, modele twarzy: " + ", ".join(args.face_models) + ") ===")
    for dev, m in results.items():
        print(f"\n{dev.upper()} ({m['gpu'] or 'procesor'}), {len(args.yolo)} modele YOLO:")
        est = estimate(m, len(args.yolo))
        for k, v in est.items():
            print(f"  {k:<36} {v:6.1f} h")
        print(f"  {'RAZEM':<36} {sum(est.values()):6.1f} h")
    (BENCH_DIR / "pomiar_czasu.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
