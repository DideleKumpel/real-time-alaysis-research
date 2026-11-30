"""Szacowanie czasu trwania benchmarku na TYM komputerze (kilka minut zamiast doby).

Mierzy na próbce klatek:
  - czas YOLO dla każdego modelu (+ ile głów czytelnych przypada na klatkę),
  - czas DeepFace dla każdego modelu twarzy (na prawdziwych wycinkach głów),
  - czas odczytu klatki i symulacji nocy,
a potem przelicza to na liczbę klatek w każdym scenariuszu (p1, p2) i w teście obciążenia.

    python estimate.py                    # wszystkie modele, 30 klatek próbki
    python estimate.py --sample 60
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import bench_config as cfg  # noqa: E402
from chokepoint import discover, read_image  # noqa: E402
from night import DEFAULT_NIGHT, simulate_night  # noqa: E402

from ai.augmentation import AUGMENTATIONS  # noqa: E402
from ai.face_embedder import FaceEmbedder  # noqa: E402
from ai.types import crop_box  # noqa: E402
from ai.yolo_detector import YoloDetector  # noqa: E402


def fmt_h(seconds: float) -> str:
    h, m = divmod(int(round(seconds / 60)), 60)
    return f"{h} h {m:02d} min" if h else f"{m} min"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=cfg.DATASET_DIR)
    ap.add_argument("--sample", type=int, default=30, help="liczba klatek do pomiaru")
    ap.add_argument("--repeats", type=int, default=cfg.REPEATS)
    ap.add_argument("--yolo", nargs="+", default=None, help="modele YOLO (domyślnie 4 bazowe + 4 nocne; 'all' = wszystkie)")
    ap.add_argument("--cameras", nargs="+", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--device", choices=["auto", "cpu"], default="auto",
                    help="cpu = wymuś procesor (pomiar szybkości bez karty graficznej)")
    args = ap.parse_args()
    cfg.apply_device(args.device)

    from runner import make_plan, scenario_sequences

    sequences, _ = discover(args.dataset)
    yolo_all = cfg.available_yolo_models()
    if args.yolo != ["all"]:
        wanted = args.yolo or list(cfg.PRESELECTED_YOLO)
        yolo_all = {k: v for k, v in yolo_all.items() if k in wanted} or yolo_all
    app_faces = list(cfg.APP_FACE_MODELS)
    all_faces = app_faces + list(cfg.EXTRA_FACE_MODELS)

    # --- próbka klatek z osobami (różne scenariusze) ---
    rng = np.random.default_rng(0)
    pool = [(s, n) for s in sequences.values() for n in s.gt]
    sample = [pool[i] for i in rng.choice(len(pool), min(args.sample, len(pool)), replace=False)]
    images = [read_image(s.frame_files[n]) for s, n in sample]

    t = time.perf_counter()
    for s, n in sample:
        read_image(s.frame_files[n])
    read_ms = (time.perf_counter() - t) * 1000 / len(sample)
    t = time.perf_counter()
    for i, img in enumerate(images):
        simulate_night(img, i, DEFAULT_NIGHT)
    night_ms = (time.perf_counter() - t) * 1000 / len(images)
    print(f"Odczyt klatki: {read_ms:.1f} ms · symulacja nocy: {night_ms:.1f} ms")

    # --- YOLO ---
    yolo_stats = {}
    crops = []
    for name, path in yolo_all.items():
        t = time.perf_counter()
        det = YoloDetector(str(path), confidence=cfg.YOLO_CONFIDENCE)
        det.load()
        load_s = time.perf_counter() - t
        heads_readable = []
        t = time.perf_counter()
        for img in images:
            _, heads = det.detect(img)
            readable = 0
            for h in heads[: cfg.MAX_FACES_PER_FRAME]:
                c = crop_box(img, h.box, cfg.FACE_CROP_MARGIN)
                if c.size and min(c.shape[:2]) >= cfg.MIN_FACE_SIZE:
                    readable += 1
                    if len(crops) < args.sample:
                        crops.append(c.copy())
            heads_readable.append(readable)
        ms = (time.perf_counter() - t) * 1000 / len(images)
        yolo_stats[name] = {"ms": ms, "load_s": load_s, "faces_per_frame": float(np.mean(heads_readable))}
        print(f"YOLO {name:<16} {ms:7.1f} ms/kl. · czytelnych twarzy/kl.: {np.mean(heads_readable):.2f} · ładowanie {load_s:.1f} s")
        del det
    if not crops:
        crops = [img[100:260, 300:440] for img in images[:10]]

    # --- modele twarzy ---
    face_stats = {}
    for name in all_faces:
        try:
            t = time.perf_counter()
            emb = FaceEmbedder(name, cfg.DEEPFACE_BACKEND)
            emb.load()
            load_s = time.perf_counter() - t
            t = time.perf_counter()
            for c in crops:
                emb.embed(c)
            ms = (time.perf_counter() - t) * 1000 / len(crops)
            face_stats[name] = {"ms": ms, "load_s": load_s}
            print(f"Twarze {name:<14} {ms:7.1f} ms/twarz · ładowanie {load_s:.1f} s (pierwsze uruchomienie pobiera wagi)")
        except Exception as exc:  # noqa: BLE001
            print(f"Twarze {name:<14} BŁĄD: {exc}")

    # --- przeliczenie na scenariusze ---
    def scenario_seconds(scenario, faces: list[str], yolos=None) -> tuple[float, dict]:
        plan = make_plan(sequences, 1, cfg.BASE_SEED + 1, cfg.FRAME_STEP, cfg.HOUSEHOLD_SIZE, None, scenario)
        unique = {(p.sequence, n) for p, frames in plan.probe_passes for n in frames}
        n_frames, n_bg = len(unique), len(plan.background)
        enroll_frames = len(plan.household) * cfg.ENROLL_SAMPLES_PER_PERSON * 1.5
        enroll_embeds = len(plan.household) * cfg.ENROLL_SAMPLES_PER_PERSON * (len(AUGMENTATIONS) + 1)
        embed_ms = sum(face_stats[f]["ms"] for f in faces if f in face_stats)
        total = 0.0
        for yname, y in yolo_stats.items():
            if yolos is not None and yname not in yolos:
                continue
            per_run = y["load_s"]
            per_run += enroll_frames * (read_ms + y["ms"]) / 1000 + enroll_embeds * embed_ms / 1000
            for cond_extra in (0.0, night_ms):            # dzień, noc
                per_run += (n_frames + n_bg) * (read_ms + cond_extra + y["ms"]) / 1000
                per_run += n_frames * y["faces_per_frame"] * embed_ms / 1000
            total += per_run
        return total * args.repeats, {"frames": n_frames, "background": n_bg}

    print("\n" + "=" * 78)
    print(f"Szacowany czas benchmarku jakości ({len(yolo_stats)} YOLO, dzień + noc, {args.repeats} przebiegi, "
          f"{cfg.FPS_DATASET / cfg.FRAME_STEP:g} kl./s)")
    print("=" * 78)
    result = {"read_ms": read_ms, "night_ms": night_ms, "yolo": yolo_stats, "faces": face_stats, "scenarios": {}}
    pre = [y for y in cfg.PRESELECTED_YOLO if y in yolo_stats]
    print(f"{'scenariusz':<62} {'klatek':>7} {'model aplikacji':>19} {'+ 4 dodatkowe':>14} {'preselekcja, 6 tw.':>17}")
    tot_app = tot_all = tot_pre = 0.0
    for key, sc in cfg.SCENARIOS.items():
        if not (scenario_sequences(sequences, sc, "enroll") and scenario_sequences(sequences, sc, "probe")):
            print(f"{sc.label:<62} {'brak danych':>7}")
            continue
        s_app, info = scenario_seconds(sc, app_faces)
        s_all, _ = scenario_seconds(sc, all_faces)
        s_pre, _ = scenario_seconds(sc, all_faces, pre)
        tot_app += s_app
        tot_all += s_all
        tot_pre += s_pre
        result["scenarios"][key] = {"seconds_app_faces": s_app, "seconds_all_faces": s_all,
                                    "seconds_preselected_all_faces": s_pre, **info}
        print(f"{sc.label:<62} {info['frames']:>7} {fmt_h(s_app):>19} {fmt_h(s_all):>14} {fmt_h(s_pre):>17}")
    print(f"{'RAZEM':<62} {'':>7} {fmt_h(tot_app):>19} {fmt_h(tot_all):>14} {fmt_h(tot_pre):>17}")
    print(f"({len(pre)} YOLO = preselekcja: {', '.join(pre)})")

    # --- test obciążenia: czas odtwarzania jest stały (czas rzeczywisty) ---
    sc = cfg.SCENARIOS[cfg.DEFAULT_SCENARIO]
    probe = scenario_sequences(sequences, sc, "probe")
    if probe:
        play = np.mean([len(s.frame_files) for s in probe]) / cfg.FPS_DATASET + 3
        load_total = play * len(args.cameras) * 2 * args.repeats
        cache = sum(len(s.frame_files) for s in probe[: max(args.cameras)]) * night_ms / 1000 / max(1, (os.cpu_count() or 2) - 1)
        print(f"\nTest obciążenia ({args.cameras} kamer, dzień + noc, {args.repeats} przebiegi, 1 kombinacja modeli): "
              f"{fmt_h(load_total + cache)} (każdy scenariusz trwa tyle, ile nagranie: ok. {play:.0f} s)")
        result["load_test_seconds"] = load_total + cache
    print("Screenshoty: ok. 2–5 min na scenariusz.")
    out = cfg.RESULTS_DIR / ("estimate_cpu.json" if args.device == "cpu" else "estimate.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nZapisano: {out}")


if __name__ == "__main__":
    main()
