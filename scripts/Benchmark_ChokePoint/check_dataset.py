"""Sprawdza, czy ChokePoint jest poprawnie rozpakowany i ile danych trafi do benchmarku.

    python check_dataset.py              # podsumowanie
    python check_dataset.py --preview    # dodatkowo zapisuje podgląd dzień | noc z oczami z ground truth
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

import bench_config as cfg
from chokepoint import build_passes, discover, read_image
from night import simulate_night


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=cfg.DATASET_DIR)
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()

    sequences, warnings = discover(args.dataset)
    print(f"Folder: {args.dataset}")
    print(f"Sekwencje z klatkami i ground truth: {len(sequences)}")
    for name, s in sorted(sequences.items()):
        persons = {f.person_id for faces in s.gt.values() for f in faces}
        passes = build_passes(s, cfg.PASS_GAP_FRAMES)
        print(f"  {name}: {len(s.frame_files):5d} klatek, {len(s.gt):5d} z twarzą, {len(persons):2d} osób, "
              f"{len(passes):3d} przejść, {len(s.background_frames):3d} pustych")
    for w in warnings:
        print(f"  UWAGA: {w}")

    from runner import scenario_sequences
    ok = False
    for key, sc in cfg.SCENARIOS.items():
        enroll_s = scenario_sequences(sequences, sc, "enroll")
        probe_s = scenario_sequences(sequences, sc, "probe")
        enroll = {f.person_id for s in enroll_s for faces in s.gt.values() for f in faces}
        probe = {f.person_id for s in probe_s for faces in s.gt.values() for f in faces}
        frames = sum(len(p.frames[::cfg.FRAME_STEP]) for s in probe_s for p in build_passes(s, cfg.PASS_GAP_FRAMES))
        multi = sum(1 for s in probe_s for v in s.gt.values() if len(v) > 1)
        ready = bool(enroll_s and probe_s and len(enroll & probe) >= 4)
        ok = ok or ready
        print(f"\n[{key}] {sc.label}: {'GOTOWY' if ready else 'BRAK DANYCH'}")
        print(f"  sekwencje rejestracji: {len(enroll_s)}, testowe: {len(probe_s)}; osoby: rejestracja {len(enroll)}, "
              f"testy {len(probe)}, wspólne {len(enroll & probe)}")
        print(f"  klatek testowych przy {cfg.FPS_DATASET / cfg.FRAME_STEP:g} kl./s: {frames}; klatek z kilkoma osobami: {multi}")

    if args.preview and sequences:
        s = sequences[sorted(sequences)[0]]
        n = sorted(s.gt)[len(s.gt) // 2]
        img = read_image(s.frame_files[n])
        for f in s.gt[n]:
            for eye in (f.left_eye, f.right_eye):
                if eye:
                    cv2.circle(img, (int(eye[0]), int(eye[1])), 4, (0, 255, 0), -1)
        night = simulate_night(read_image(s.frame_files[n]), seed=0)
        out = cfg.BENCH_DIR / "preview_day_night.jpg"
        ok_, enc = cv2.imencode(".jpg", np.hstack([img, night]))
        enc.tofile(str(out))
        print(f"\nPodgląd (zielone kropki = oczy z ground truth): {out}")

    print("\nWYNIK:", "OK — można uruchamiać benchmark" if ok else "PROBLEM — sprawdź uwagi powyżej")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
