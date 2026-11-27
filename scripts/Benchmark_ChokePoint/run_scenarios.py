"""Testy scenariuszowe na ChokePoint portal 2 (wejście): jak pipeline Guardian działa w różnych warunkach.

Dwa osobne testy, każdy z własnym folderem wyników i raportem:

  oswietlenie  P2E sesje S1–S4: rejestracja domowników z S1 (oryginał), testy S2–S4 w warunkach:
               wnętrze (oryginał), zewnątrz: pełne słońce / pod słońce / pochmurno / zmierzch, noc IR.
               Warunki zewnętrzne i noc są symulowane (lighting.py, night.py) — ChokePoint nagrano w budynku.
  tlum         P2E_S5 (grupa osób naraz) vs pojedyncze przejścia P2E_S2, rejestracja z P2E_S1.

Przykłady (uruchamiać z folderu scripts/Benchmark_ChokePoint):
    python run_scenarios.py --check                         # co jest na dysku + podgląd warunków
    python run_scenarios.py --quick                         # szybki test obu scenariuszy
    python run_scenarios.py --test oswietlenie              # tylko oświetlenie, wszystkie modele YOLO
    python run_scenarios.py --test tlum --yolo desktop/yolo26s yolov8m
    python run_scenarios.py --test oswietlenie --conditions day sun backlight
    python run_scenarios.py --report-only results/2026-11-14_2200_P2E_oswietlenie
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import bench_config as cfg  # noqa: E402
from chokepoint import build_passes, discover, read_image  # noqa: E402
from lighting import ALL_CONDITIONS, CONDITION_LABELS, all_params  # noqa: E402

GROUP = "P2E"
CROWD_SESSION = "S5"
BASELINE_SESSION = "S2"
QUICK_YOLO = ("desktop/yolo26s", "yolov8n")
TESTS = ("oswietlenie", "tlum")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", nargs="+", default=list(TESTS), choices=TESTS, help="które testy uruchomić")
    ap.add_argument("--dataset", type=Path, default=cfg.DATASET_DIR)
    ap.add_argument("--yolo", nargs="+", help="modele YOLO (domyślnie wszystkie, patrz run_benchmark.py --list-models)")
    ap.add_argument("--face-models", nargs="+", help="modele DeepFace (domyślnie modele z aplikacji)")
    ap.add_argument("--conditions", nargs="+", default=list(ALL_CONDITIONS), choices=ALL_CONDITIONS,
                    help="warunki testu oświetlenia")
    ap.add_argument("--crowd-conditions", nargs="+", default=["day"], choices=ALL_CONDITIONS,
                    help="warunki testu tłumu (domyślnie tylko oryginał)")
    ap.add_argument("--repeats", type=int, default=cfg.REPEATS)
    ap.add_argument("--frame-step", type=int, default=cfg.FRAME_STEP)
    ap.add_argument("--household", type=int, default=cfg.HOUSEHOLD_SIZE)
    ap.add_argument("--max-passes", type=int, default=None, help="oświetlenie: limit przejść na sekwencję")
    ap.add_argument("--max-frames", type=int, default=None, help="tłum: limit klatek na sekwencję")
    ap.add_argument("--no-augmentation", action="store_true")
    ap.add_argument("--quick", action="store_true",
                    help="2 modele YOLO, 1 przebieg, co 15. klatka, maks. 4 przejścia / 120 klatek na sekwencję")
    ap.add_argument("--report-only", type=Path, default=None, help="przelicz raport z folderu wyników")
    ap.add_argument("--check", action="store_true", help="tylko sprawdź dane i zapisz podgląd warunków")
    return ap.parse_args()


def _hardware() -> str:
    from run_benchmark import hardware_info
    return hardware_info()


def _out_dir(test: str, quick: bool) -> Path:
    d = cfg.RESULTS_DIR / f"{datetime.now():%Y-%m-%d_%H%M}_{GROUP}_{test}{'_quick' if quick else ''}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _preview(sequences, out: Path) -> Path | None:
    import cv2
    import numpy as np
    from lighting import apply_condition

    seqs = [s for s in sequences.values() if s.gt]
    if not seqs:
        return None
    s = sorted(seqs, key=lambda q: q.name)[0]
    n = max(s.gt, key=lambda k: max(f.eye_distance for f in s.gt[k]))     # twarz najbliżej kamery
    base = read_image(s.frame_files[n])
    tiles = []
    for cond in ALL_CONDITIONS:
        t = apply_condition(cond, base, seed=0).copy()
        cv2.putText(t, cond, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(t, cond, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(t)
    grid = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
    ok, enc = cv2.imencode(".jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
    enc.tofile(str(out))
    return out


def check(dataset: Path) -> bool:
    labelled, warnings = discover(dataset, groups=(GROUP,))
    everything, _ = discover(dataset, groups=(GROUP,), require_gt=False)
    print(f"Folder: {dataset}")
    for name, s in sorted(everything.items()):
        persons = {f.person_id for faces in s.gt.values() for f in faces}
        passes = build_passes(s, cfg.PASS_GAP_FRAMES) if s.gt else []
        gt = f"{len(s.gt):5d} z twarzą, {len(persons):2d} osób, {len(passes):3d} przejść" if s.gt else "brak ground truth"
        print(f"  {name:<14} {len(s.frame_files):5d} klatek, {gt}")
    for w in warnings:
        if CROWD_SESSION not in w:
            print(f"  UWAGA: {w}")
    sessions = {s.session for s in labelled.values()}
    crowd = [s for s in everything.values() if s.session == CROWD_SESSION]
    ok_light = {"S1", "S2", "S3", "S4"} <= sessions
    ok_crowd = bool(crowd) and "S1" in sessions and BASELINE_SESSION in sessions
    print(f"\nTest „oswietlenie”: {'OK' if ok_light else 'BRAK DANYCH (potrzebne P2E_S1–S4 z ground truth)'}")
    print(f"Test „tlum”: {'OK' if ok_crowd else 'BRAK DANYCH (potrzebne P2E_S5 oraz P2E_S1, P2E_S2)'}"
          + (f" — {len(crowd)} sekwencji tłumu, ground truth: {'tak' if any(s.gt for s in crowd) else 'nie (ocena bez etykiet)'}" if crowd else ""))
    out = _preview(labelled, cfg.BENCH_DIR / "podglad_warunkow.jpg")
    if out:
        print(f"Podgląd warunków oświetlenia: {out}")
    return ok_light or ok_crowd


def run_lighting(args, yolo_models, face_models) -> Path:
    from report_scenarios import build_lighting_report
    from runner import BenchmarkRunner, make_plan

    sequences, warnings = discover(args.dataset, groups=(GROUP,), sessions=("S1", "S2", "S3", "S4"))
    for w in warnings:
        print(f"  uwaga: {w}")
    out_dir = _out_dir("oswietlenie", args.quick)
    meta = {"test": "oswietlenie", "started": datetime.now().isoformat(timespec="seconds"),
            "dataset": str(args.dataset), "sequences": sorted(sequences), "yolo_models": list(yolo_models),
            "face_models": face_models, "conditions": args.conditions, "repeats": args.repeats,
            "seeds": [cfg.BASE_SEED + r for r in range(1, args.repeats + 1)], "frame_step": args.frame_step,
            "household": args.household, "max_passes": args.max_passes, "augmentation": not args.no_augmentation,
            "sensitivity": cfg.SENSITIVITY_LEVEL, "yolo_confidence": cfg.YOLO_CONFIDENCE,
            "face_thresholds": {m: cfg.face_threshold(m) for m in face_models},
            "enroll_sessions": cfg.ENROLL_SESSIONS, "probe_sessions": cfg.PROBE_SESSIONS,
            "condition_params": {c: p for c, p in all_params().items() if c in args.conditions}}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    _preview(sequences, out_dir / "podglad_warunkow.jpg")
    print(f"\n##### Test: oświetlenie → {out_dir}")
    print("Warunki: " + ", ".join(CONDITION_LABELS[c] for c in args.conditions))

    runner = BenchmarkRunner(sequences, yolo_models, face_models, out_dir, conditions=args.conditions,
                             use_augmentation=not args.no_augmentation)
    t0 = time.perf_counter()
    for run in range(1, args.repeats + 1):
        seed = cfg.BASE_SEED + run
        plan = make_plan(sequences, run, seed, args.frame_step, args.household, args.max_passes)
        print(f"\n=== Przebieg {run}/{args.repeats} (ziarno {seed}): {len(plan.probe_passes)} przejść, "
              f"{sum(len(f) for _, f in plan.probe_passes)} klatek × {len(args.conditions)} warunków, "
              f"domownicy: {', '.join(plan.household)}")
        runner.run(plan, resume=True)
    meta.update(finished=datetime.now().isoformat(timespec="seconds"),
                duration_min=round((time.perf_counter() - t0) / 60, 1), hardware=_hardware())
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return build_lighting_report(out_dir, meta)


def run_crowd(args, yolo_models, face_models) -> Path:
    from crowd import CrowdRunner, build_crowd_report, make_crowd_plan

    labelled, _ = discover(args.dataset, groups=(GROUP,), sessions=("S1", BASELINE_SESSION))
    everything, _ = discover(args.dataset, groups=(GROUP,), sessions=(CROWD_SESSION,), require_gt=False)
    enroll = [s for s in labelled.values() if s.session in cfg.ENROLL_SESSIONS]
    baseline = [s for s in labelled.values() if s.session == BASELINE_SESSION]
    crowd = list(everything.values())
    if not crowd:
        sys.exit(f"Brak sekwencji {GROUP}_{CROWD_SESSION}. Uruchom: python run_scenarios.py --check")
    sequences = {s.name: s for s in enroll + baseline + crowd}
    out_dir = _out_dir("tlum", args.quick)
    meta = {"test": "tlum", "started": datetime.now().isoformat(timespec="seconds"), "dataset": str(args.dataset),
            "crowd_sequences": sorted(s.name for s in crowd), "baseline_sequences": sorted(s.name for s in baseline),
            "enroll_sequences": sorted(s.name for s in enroll), "yolo_models": list(yolo_models),
            "face_models": face_models, "conditions": args.crowd_conditions, "repeats": args.repeats,
            "seeds": [cfg.BASE_SEED + r for r in range(1, args.repeats + 1)], "frame_step": args.frame_step,
            "household": args.household, "max_frames": args.max_frames, "augmentation": not args.no_augmentation,
            "sensitivity": cfg.SENSITIVITY_LEVEL, "face_thresholds": {m: cfg.face_threshold(m) for m in face_models}}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n##### Test: tłum → {out_dir}")

    runner = CrowdRunner(sequences, yolo_models, face_models, out_dir, args.crowd_conditions,
                         use_augmentation=not args.no_augmentation)
    t0 = time.perf_counter()
    for run in range(1, args.repeats + 1):
        seed = cfg.BASE_SEED + run
        plan = make_crowd_plan(enroll, crowd, baseline, run, seed, args.frame_step, args.household, args.max_frames)
        print(f"\n=== Przebieg {run}/{args.repeats} (ziarno {seed}): zarejestrowani {len(plan.everyone)}, "
              f"wariant mieszany: {', '.join(plan.household)}; klatki: "
              + ", ".join(f"{q} {len(f)}" for _, q, f in plan.frames))
        runner.run(plan)
    meta.update(finished=datetime.now().isoformat(timespec="seconds"),
                duration_min=round((time.perf_counter() - t0) / 60, 1), hardware=_hardware())
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return build_crowd_report(out_dir, meta)


def main():
    args = parse_args()
    import report_scenarios  # noqa: F401  (etykiety warunków dla raportów)

    if args.report_only:
        meta = json.loads((args.report_only / "meta.json").read_text(encoding="utf-8"))
        if meta.get("test") == "tlum":
            from crowd import build_crowd_report
            print(f"Raport: {build_crowd_report(args.report_only)}")
        else:
            print(f"Raport: {report_scenarios.build_lighting_report(args.report_only)}")
        return
    if args.check:
        sys.exit(0 if check(args.dataset) else 1)

    yolo_all = cfg.available_yolo_models()
    if args.quick:
        args.repeats = 1 if args.repeats == cfg.REPEATS else args.repeats
        args.frame_step = 15 if args.frame_step == cfg.FRAME_STEP else args.frame_step
        args.max_passes = args.max_passes or 4
        args.max_frames = args.max_frames or 120
        args.yolo = args.yolo or [m for m in QUICK_YOLO if m in yolo_all]
    names = args.yolo or list(yolo_all)
    unknown = [y for y in names if y not in yolo_all]
    if unknown:
        sys.exit(f"Nieznane modele YOLO: {unknown}. Dostępne: {list(yolo_all)}")
    yolo_models = {n: yolo_all[n] for n in names}
    face_models = args.face_models or list(cfg.APP_FACE_MODELS)
    bad = [m for m in face_models if m not in list(cfg.APP_FACE_MODELS) + list(cfg.EXTRA_FACE_MODELS)]
    if bad:
        sys.exit(f"Nieznane modele twarzy: {bad}")
    print(f"YOLO: {', '.join(yolo_models)} · modele twarzy: {', '.join(face_models)} · przebiegi: {args.repeats}")

    reports = []
    if "oswietlenie" in args.test:
        reports.append(run_lighting(args, yolo_models, face_models))
    if "tlum" in args.test:
        reports.append(run_crowd(args, yolo_models, face_models))
    print("\nGotowe. Raporty:\n  " + "\n  ".join(str(r) for r in reports))


if __name__ == "__main__":
    main()
