"""Benchmark pipeline'u Guardian (YOLO × model twarzy) na zbiorze ChokePoint: dzień i symulowana noc.

Przykłady (uruchamiać z folderu scripts/Benchmark_ChokePoint):
    python run_benchmark.py --list-models                 # pokaż dostępne modele
    python run_benchmark.py --quick                       # test działania (2 modele YOLO, 1 przebieg, kilka przejść na sekwencję)
    python run_benchmark.py                               # pełny benchmark: 8 YOLO (4 bazowe + 4 nocne) × model twarzy aplikacji (SFace), 3 przebiegi
    python run_benchmark.py --extra-face-models           # + Facenet512, Facenet, ArcFace, VGG-Face, GhostFaceNet
    python run_benchmark.py --scenarios p2                # tylko wybrane scenariusze
    python run_benchmark.py --resume results/2026-11-14_2100   # dokończ przerwany benchmark
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

# TensorFlow (DeepFace) i PyTorch (YOLO) na jednym GPU: TF nie może zająć całej pamięci karty.
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import bench_config as cfg  # noqa: E402  (dodaje Guardian.Desktop do sys.path)
from chokepoint import discover  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=cfg.DATASET_DIR, help="folder ChokePoint")
    ap.add_argument("--yolo", nargs="+", help="nazwy modeli YOLO (domyślnie 4 bazowe i 4 nocne: "
                    + ", ".join(cfg.PRESELECTED_YOLO) + "; --yolo all = wszystkie)")
    ap.add_argument("--face-models", nargs="+", help="modele DeepFace (domyślnie modele z aplikacji)")
    ap.add_argument("--extra-face-models", action="store_true", help="dodaj Facenet512, Facenet, ArcFace, VGG-Face, GhostFaceNet")
    ap.add_argument("--scenarios", nargs="+", choices=list(cfg.SCENARIOS), default=None,
                    help="p1 = portal 1 (wnętrze), p2 = portal 2 (zmienne światło); domyślnie wszystkie z danymi")
    ap.add_argument("--conditions", nargs="+", default=["day", "night"], choices=["day", "night"])
    ap.add_argument("--repeats", type=int, default=cfg.REPEATS)
    ap.add_argument("--frame-step", type=int, default=cfg.FRAME_STEP,
                    help=f"co która klatka z nagrania 30 kl./s; domyślnie {cfg.FRAME_STEP} = "
                         f"{cfg.ANALYSIS_MAX_FPS:g} kl./s jak ANALYSIS_MAX_FPS w aplikacji")
    ap.add_argument("--household", type=int, default=cfg.HOUSEHOLD_SIZE, help="liczba domowników")
    ap.add_argument("--max-passes", type=int, default=None, help="limit przejść osób na sekwencję (szybszy test)")
    ap.add_argument("--no-augmentation", action="store_true", help="galeria bez wariantów (tylko oryginały)")
    ap.add_argument("--quick", action="store_true",
                    help="test działania (nie do wyników): 2 modele YOLO, 1 przebieg, 4 przejścia na sekwencję")
    ap.add_argument("--out", type=str, default=None, help="nazwa folderu wyników w results/")
    ap.add_argument("--resume", type=Path, default=None, help="folder wyników do dokończenia")
    ap.add_argument("--report-only", type=Path, default=None, help="tylko przelicz raport i wykresy z folderu wyników")
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--device", choices=["auto", "cpu"], default="auto",
                    help="cpu = wymuś procesor (pomiar szybkości bez karty graficznej)")
    return ap.parse_args()


def hardware_info() -> str:
    parts = [platform.platform(), platform.processor() or platform.machine()]
    try:
        import torch
        parts.append(f"torch {torch.__version__}, CUDA: " +
                     (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "brak (CPU)"))
    except Exception:  # noqa: BLE001
        pass
    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices("GPU")
        parts.append(f"tensorflow {tf.__version__}, GPU dla TF: {len(gpus)}")
    except Exception:  # noqa: BLE001
        pass
    return " · ".join(parts)


def _scenario_available(sequences, scenario) -> bool:
    from runner import scenario_sequences
    return bool(scenario_sequences(sequences, scenario, "enroll")) and bool(scenario_sequences(sequences, scenario, "probe"))


def main():
    args = parse_args()
    cfg.apply_device(args.device)
    from report import build_report, build_scenario_comparison

    if args.report_only:
        target = args.report_only
        dirs = [d for d in sorted(target.iterdir()) if (d / "raw").exists()] if not (target / "raw").exists() else [target]
        for d in dirs:
            print(f"Raport: {build_report(d)}")
        if len(dirs) > 1:
            print(f"Porównanie: {build_scenario_comparison(target)}")
        return

    yolo_all = cfg.available_yolo_models()
    face_all = list(cfg.APP_FACE_MODELS) + list(cfg.EXTRA_FACE_MODELS)
    if args.list_models:
        print("Modele YOLO:")
        for name, path in yolo_all.items():
            print(f"  {name:<16} {path}")
        print("Modele twarzy (aplikacja):", ", ".join(cfg.APP_FACE_MODELS))
        print("Modele twarzy (--extra-face-models):", ", ".join(cfg.EXTRA_FACE_MODELS))
        print("Scenariusze:", ", ".join(f"{k} ({v.label})" for k, v in cfg.SCENARIOS.items()))
        return

    print(f"Zbiór: {args.dataset}")
    sequences, warnings = discover(args.dataset)
    for w in warnings:
        print(f"  uwaga: {w}")
    if not sequences:
        sys.exit("Nie znaleziono sekwencji z ground truth. Uruchom: python check_dataset.py")

    if args.resume:
        out_dir = args.resume
        top = json.loads((out_dir / "benchmark.json").read_text(encoding="utf-8"))
        scenario_keys = top["scenarios"]
        for k, v in top.get("args", {}).items():
            setattr(args, k, v)
    else:
        if args.quick:
            args.repeats = 1 if args.repeats == cfg.REPEATS else args.repeats
            args.max_passes = args.max_passes or 4
            args.yolo = args.yolo or [m for m in cfg.QUICK_YOLO if m in yolo_all]
        requested = args.scenarios or list(cfg.SCENARIOS)
        scenario_keys = [k for k in requested if _scenario_available(sequences, cfg.SCENARIOS[k])]
        for k in requested:
            if k not in scenario_keys:
                print(f"  uwaga: scenariusz {k} pominięty — brak danych ({cfg.SCENARIOS[k].label})")
        if not scenario_keys:
            sys.exit("Żaden scenariusz nie ma kompletnych danych.")
        name = args.out or datetime.now().strftime("%Y-%m-%d_%H%M") + ("_quick" if args.quick else "") + ("_cpu" if args.device == "cpu" else "")
        out_dir = cfg.RESULTS_DIR / name
        out_dir.mkdir(parents=True, exist_ok=True)
        saved = {k: getattr(args, k) for k in ("yolo", "face_models", "extra_face_models", "conditions", "repeats",
                                                 "frame_step", "household", "max_passes", "no_augmentation", "device")}
        (out_dir / "benchmark.json").write_text(json.dumps({"scenarios": scenario_keys, "args": saved}, indent=2),
                                                encoding="utf-8")

    t_all = time.perf_counter()
    for key in scenario_keys:
        scenario = cfg.SCENARIOS[key]
        sc_dir = out_dir / key
        meta_path = sc_dir / "meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("finished") and args.resume:
                print(f"\n### {scenario.label}: już gotowe — pomijam")
                continue
            yolo_models = {n: yolo_all[n] for n in meta["yolo_models"]}
            face_models = meta["face_models"]
        else:
            if args.yolo == ["all"]:
                yolo_names = list(yolo_all)
            else:
                yolo_names = args.yolo or list(cfg.PRESELECTED_YOLO)   # brak któregoś = błąd niżej, nie ciche pominięcie
            unknown = [y for y in yolo_names if y not in yolo_all]
            if unknown:
                sys.exit(f"Nieznane modele YOLO: {unknown}. Dostępne: {list(yolo_all)}")
            yolo_models = {n: yolo_all[n] for n in yolo_names}
            face_models = list(args.face_models or cfg.APP_FACE_MODELS)
            if args.extra_face_models:
                face_models += [m for m in cfg.EXTRA_FACE_MODELS if m not in face_models]
            bad = [m for m in face_models if m not in face_all]
            if bad:
                sys.exit(f"Nieznane modele twarzy: {bad}. Dostępne: {face_all}")
            from runner import scenario_sequences
            used = scenario_sequences(sequences, scenario, "enroll") + scenario_sequences(sequences, scenario, "probe")
            sc_dir.mkdir(parents=True, exist_ok=True)
            meta = {
                "scenario": key, "scenario_label": scenario.label,
                "started": datetime.now().isoformat(timespec="seconds"),
                "dataset": str(args.dataset), "sequences": [s.name for s in used],
                "yolo_models": list(yolo_models), "face_models": face_models,
                "conditions": args.conditions, "repeats": args.repeats,
                "seeds": [cfg.BASE_SEED + r for r in range(1, args.repeats + 1)],
                "frame_step": args.frame_step, "household": args.household, "max_passes": args.max_passes,
                "augmentation": not args.no_augmentation, "sensitivity": cfg.SENSITIVITY_LEVEL,
                "yolo_confidence": cfg.YOLO_CONFIDENCE,
                "face_thresholds": {m: cfg.face_threshold(m) for m in face_models},
                "enroll_sessions": scenario.enroll_sessions, "probe_sessions": scenario.probe_sessions,
                "night_params": __import__("night").DEFAULT_NIGHT.as_dict(),
            }
            meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

        print(f"\n### Scenariusz {key}: {scenario.label}")
        print(f"Wyniki: {sc_dir}")
        print(f"YOLO: {', '.join(yolo_models)}")
        print(f"Modele twarzy: {', '.join(face_models)} · warunki: {', '.join(meta['conditions'])} · "
              f"przebiegi: {meta['repeats']} · {cfg.FPS_DATASET / meta['frame_step']:g} kl./s analizy")

        from runner import BenchmarkRunner, make_plan

        runner = BenchmarkRunner(sequences, yolo_models, face_models, sc_dir, conditions=meta["conditions"],
                                 use_augmentation=meta["augmentation"])
        t0 = time.perf_counter()
        for run in range(1, meta["repeats"] + 1):
            seed = cfg.BASE_SEED + run
            plan = make_plan(sequences, run, seed, meta["frame_step"], meta["household"], meta.get("max_passes"), scenario)
            frames = sum(len(f) for _, f in plan.probe_passes)
            print(f"\n=== {key} · przebieg {run}/{meta['repeats']} (ziarno {seed}): {len(plan.probe_passes)} przejść, "
                  f"{frames} klatek testowych, domownicy: {', '.join(plan.household)}")
            runner.run(plan, resume=True)

        meta["finished"] = datetime.now().isoformat(timespec="seconds")
        meta["duration_min"] = round((time.perf_counter() - t0) / 60, 1)
        meta["hardware"] = hardware_info()
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Raport scenariusza: {build_report(sc_dir, meta)}")

    if len(scenario_keys) > 1:
        print(f"\nPorównanie scenariuszy: {build_scenario_comparison(out_dir)}")
    print(f"\nGotowe w {(time.perf_counter() - t_all) / 60:.1f} min. Wyniki: {out_dir}")


if __name__ == "__main__":
    main()
