"""Porownanie YOLO26m V1 / V2a / V2b miarami waznymi dla aplikacji Guardian.

Uruchomic po porownaj.py (bierze z niego YAML zbioru rozlacznego, migawke wag V2b i wyniki.csv):
    python scripts/YOLO/output/porownanie_V1_V2_2026-12-09/aplikacja.py

Miary (kolejnosc wg waznosci w aplikacji):
  1. ChokePoint (protokol z YOLO_Night_FineTuning.ipynb): recall glowy = ramka head zawiera srodek oczu z GT,
     scenariusze p1/p2, dzien/noc (DEFAULT_NIGHT), YoloDetector aplikacji z confidence=cfg.YOLO_CONFIDENCE.
  2. Falszywe glowy na pustej klatce (klatki tla ChokePoint z component_benchmark.collect_items).
  3. Czytelne wycinki: ramka glowy z min. bokiem >= cfg.MIN_FACE_SIZE (odsetek probek).
  4. P i R klasy Human head przy conf 0.45 na rozlacznej czesci Open Images (1381 zdjec).
  5. Szybkosc CPU: predict test.png, imgsz 640, 5 rozgrzewek + 30 pomiarow.
  6. AP50 glowy i mAP50-95 (z wyniki.csv).
"""
from __future__ import annotations

import csv
import os
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "Benchmark_ChokePoint"))

import bench_config as cfg  # noqa: E402  (ustawia sciezke do Guardian.Desktop)
import component_benchmark as cb  # noqa: E402
from chokepoint import discover  # noqa: E402
from ai.yolo_detector import YoloDetector  # noqa: E402
from ultralytics import YOLO  # noqa: E402

MODELS = {
    "V1": ROOT / "models/YOLO/yolo26m_V1_S10000_E150_IMG800/weights/best.pt",
    "V2a": ROOT / "models/YOLO/yolo26m_V2_S10000_E150_IMG800/weights/best.pt",
    "V2b": OUT / "wagi/V2b_best.pt",
}
HEAD = 1
CONF = 0.45
SCEN = ["p1", "p2"]
CONDS = ["day", "night"]


def chokepoint() -> dict:
    sequences, _ = discover(cfg.DATASET_DIR)
    data = {k: cb.collect_items(sequences, cfg.SCENARIOS[k], 4, cfg.BASE_SEED) for k in SCEN}
    res = {}
    for mt, mp in MODELS.items():
        det = YoloDetector(str(mp), confidence=cfg.YOLO_CONFIDENCE)
        det.load()
        r = {}
        bg_frames = bg_heads = 0
        for key in SCEN:
            d = data[key]
            if not d:
                print(f"{key}: brak danych ChokePoint")
                continue
            for cond in CONDS:
                hits = readable = 0
                for p in d["probes"]:
                    _, heads = det.detect(cb.load(sequences, p["sequence"], p["frame"], cond))
                    h = cb.head_for(heads, p["gt"].eye_center)
                    if h is not None:
                        hits += 1
                        x1, y1, x2, y2 = h.box
                        readable += int(min(x2 - x1, y2 - y1) >= cfg.MIN_FACE_SIZE)
                n = len(d["probes"])
                r[f"recall_glowy_{key}_{cond}"] = hits / n
                r[f"czytelne_{key}_{cond}"] = readable / n
                r[f"probek_{key}"] = n
                for seq, frame in d["background"]:
                    _, heads = det.detect(cb.load(sequences, seq, frame, cond))
                    bg_frames += 1
                    bg_heads += len(heads)
                print(mt, key, cond, round(hits / n, 3), flush=True)
        r["falszywe_glowy_na_pusta_klatke"] = bg_heads / max(1, bg_frames)
        r["pustych_klatek"] = bg_frames
        res[mt] = r
        del det
    return res


def head_pr() -> dict:
    res = {}
    px = np.linspace(0, 1, 1000)
    j = int(np.searchsorted(px, CONF))
    for mt, mp in MODELS.items():
        m = YOLO(str(mp)).val(data=str(OUT / "rozlaczna_1381.yaml"), imgsz=800, batch=16, device=0, plots=False,
                              verbose=False, project=str(OUT / "runs_aplikacja"), name=mt, exist_ok=True)
        i = list(map(int, m.box.ap_class_index)).index(HEAD)
        res[mt] = {"P_glowy@0.45": float(m.box.p_curve[i, j]), "R_glowy@0.45": float(m.box.r_curve[i, j])}
    return res


def cpu_speed() -> dict:
    img = str(ROOT / "scripts/YOLO/test.png")
    res = {}
    for mt, mp in MODELS.items():
        m = YOLO(str(mp))
        for _ in range(5):
            m.predict(img, imgsz=640, device="cpu", verbose=False)
        t = time.perf_counter()
        for _ in range(30):
            m.predict(img, imgsz=640, device="cpu", verbose=False)
        dt = (time.perf_counter() - t) / 30
        res[mt] = {"ms_cpu": dt * 1000, "kl_s_cpu": 1 / dt}
    return res


def main():
    base = {}
    with (OUT / "wyniki.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["zbior"] == "rozlaczna_1381":
                base[r["model"]] = {"AP50_glowy": float(r["AP50_Head"]), "mAP50_95": float(r["mAP50_95"])}
    parts = [chokepoint(), head_pr(), cpu_speed(), base]
    rows = []
    for mt in MODELS:
        row = {"model": mt}
        for p in parts:
            row.update(p.get(mt, {}))
        rows.append(row)
    with (OUT / "wyniki_aplikacja.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    pct = lambda v: f"{100 * v:.1f}%"
    cols = [("Recall głowy ChokePoint dzień P1", "recall_glowy_p1_day", pct),
            ("dzień P2", "recall_glowy_p2_day", pct),
            ("noc P1", "recall_glowy_p1_night", pct),
            ("noc P2", "recall_glowy_p2_night", pct),
            ("Fałszywe głowy / pusta klatka", "falszywe_glowy_na_pusta_klatke", lambda v: f"{v:.3f}"),
            ("Czytelne wycinki dzień P1", "czytelne_p1_day", pct),
            ("dzień P2", "czytelne_p2_day", pct),
            ("noc P1", "czytelne_p1_night", pct),
            ("noc P2", "czytelne_p2_night", pct),
            ("P głowy @0,45 (OI 1381)", "P_glowy@0.45", lambda v: f"{v:.3f}"),
            ("R głowy @0,45 (OI 1381)", "R_glowy@0.45", lambda v: f"{v:.3f}"),
            ("kl./s CPU (640 px)", "kl_s_cpu", lambda v: f"{v:.1f}"),
            ("AP50 głowy (OI 1381)", "AP50_glowy", lambda v: f"{v:.3f}"),
            ("mAP50-95 (OI 1381)", "mAP50_95", lambda v: f"{v:.3f}")]
    lines = ["| miara | " + " | ".join(MODELS) + " |", "|---|" + "---:|" * len(MODELS)]
    for label, k, fmt in cols:
        lines.append(f"| {label} | " + " | ".join(fmt(r[k]) if k in r else "–" for r in rows) + " |")
    table = "\n".join(lines)
    n_bg = rows[0].get("pustych_klatek", 0)
    sec = f"""

## Miary aplikacji Guardian (aplikacja.py)

Próg pewności YOLO = {cfg.YOLO_CONFIDENCE} (profil czułości aplikacji), detektor `YoloDetector` z aplikacji.
ChokePoint: P1 {rows[0].get('probek_p1', '–')} próbek, P2 {rows[0].get('probek_p2', '–')} próbek; noc = `DEFAULT_NIGHT`;
puste klatki: {n_bg} (P1+P2, dzień i noc). Czytelny wycinek: min. bok ramki głowy ≥ {cfg.MIN_FACE_SIZE} px.
CPU: {os.cpu_count()} wątków logicznych, test.png, imgsz 640, 5 rozgrzewek + 30 pomiarów.

{table}
"""
    with (OUT / "RAPORT.md").open("a", encoding="utf-8") as f:
        f.write(sec)
    print(table)


if __name__ == "__main__":
    main()
