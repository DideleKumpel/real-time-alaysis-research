"""Uruchamia wszystko po kolei: kontrola danych → test działania → benchmark jakości (wszystkie scenariusze)
→ test obciążenia (1/2/4/8 kamer) → benchmark czasowy ONNX → screenshoty do prezentacji.

    python run_all.py                 # pełny zestaw (z dodatkowymi modelami twarzy)
    python run_all.py --skip-quick    # bez testu działania
    python run_all.py --resume results\\2026-11-14_2200   # dokończ przerwany benchmark jakości

Każdy krok jest osobnym procesem; błąd jednego kroku przerywa całość (żeby nie liczyć godzinami na złych danych).
Log z całości: results/run_all_<data>.log
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-quick", action="store_true")
    ap.add_argument("--no-extra-face-models", action="store_true")
    ap.add_argument("--resume", type=str, default=None, help="folder benchmarku jakości do dokończenia")
    ap.add_argument("--skip-load", action="store_true")
    ap.add_argument("--skip-screens", action="store_true")
    ap.add_argument("--skip-onnx", action="store_true", help="bez benchmarku czasowego ONNX")
    args = ap.parse_args()

    (HERE / "results").mkdir(exist_ok=True)
    log_path = HERE / "results" / f"run_all_{datetime.now():%Y-%m-%d_%H%M}.log"
    extra = [] if args.no_extra_face_models else ["--extra-face-models"]
    steps = [("Kontrola danych", ["check_dataset.py"])]
    if not args.skip_quick and not args.resume:
        steps.append(("Test działania", ["run_benchmark.py", "--quick", "--scenarios", "p1"]))
    steps.append(("Benchmark jakości (wszystkie scenariusze)",
                  ["run_benchmark.py", "--resume", args.resume] if args.resume else ["run_benchmark.py", *extra]))
    if not args.skip_load:
        steps.append(("Test obciążenia 1/2/4/8 kamer", ["load_test.py"]))
    steps.append(("Statystyki komponentów (YOLO / model twarzy osobno)", ["component_benchmark.py", *extra]))
    if not args.skip_onnx:
        steps.append(("Benchmark czasowy ONNX", ["onnx_benchmark.py"]))
    if not args.skip_screens:
        for sc in ("p1", "p2"):
            steps.append((f"Screenshoty {sc}", ["visualize.py", "--scenario", sc, "--examples", "4"]))

    with log_path.open("a", encoding="utf-8") as log:
        for title, cmd in steps:
            t0 = time.perf_counter()
            banner = f"\n{'=' * 70}\n{datetime.now():%H:%M:%S}  {title}: python {' '.join(cmd)}\n{'=' * 70}"
            print(banner, flush=True)
            log.write(banner + "\n")
            proc = subprocess.Popen([sys.executable, "-u", *cmd], cwd=HERE, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            code = proc.wait()
            msg = f"--> {title}: {'OK' if code == 0 else f'BŁĄD (kod {code})'} po {(time.perf_counter() - t0) / 60:.1f} min"
            print(msg, flush=True)
            log.write(msg + "\n")
            if code != 0:
                if title.startswith("Screenshoty"):
                    continue          # brak danych dla scenariusza nie przekreśla reszty
                sys.exit(code)
    print(f"\nWszystko gotowe. Log: {log_path}")


if __name__ == "__main__":
    main()
