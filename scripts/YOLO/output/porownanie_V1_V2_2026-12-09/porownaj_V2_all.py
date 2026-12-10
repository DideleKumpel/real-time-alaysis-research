"""Porownanie wszystkich modeli V1 i V2 miarami aplikacji Guardian (ten sam protokol co aplikacja.py).

    python scripts/YOLO/output/porownanie_V1_V2_2026-12-09/porownaj_V2_all.py [--dry-run]

Modele: V1 (4 bazowe + 4 nocne), V2b (migawka wagi/V2b_best.pt), V2 dzienne *_V2_S12000_* (8) i V2 nocne *-night_V2_* (4).
Miary (kolejnosc wg waznosci w aplikacji):
  1. ChokePoint: recall glowy (ramka head zawiera srodek oczu z GT), p1/p2, dzien/noc (DEFAULT_NIGHT),
     YoloDetector aplikacji z confidence=cfg.YOLO_CONFIDENCE (sam model, bez pary dzien/noc).
  2. Falszywe glowy na pusta klatke (klatki tla ChokePoint, dzien i noc).
  3. Czytelne wycinki (min. bok ramki glowy >= cfg.MIN_FACE_SIZE).
  4. P i R glowy przy conf 0.45, AP50 glowy i osoby, mAP50-95 na Open Images rozlacznych z treningiem
     wszystkich modeli: rozlaczna_1381 (etykiety tylko klasy Person) i pelne_447 (podzbior 1381 z kompletnymi
     etykietami osob: Man/Woman/Boy/Girl jako Person, z Person&Head_DataSet_V2_train12k/labels/val).
  5. kl./s na CPU (test.png, 640 px, 5 rozgrzewek + 30 pomiarow).
Wyniki kazdego modelu sa zapisywane od razu w cache_V2_all/ (po przerwaniu liczy tylko brakujace).
Wyjscie: wyniki_aplikacja_V2_all.csv, RAPORT_V2.md (stare pliki nie sa nadpisywane).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
MODELS_DIR = ROOT / "models" / "YOLO"
DS_OLD = ROOT / "datasets" / "Person&Head_DataSet_V2"
DS_NEW = ROOT / "datasets" / "Person&Head_DataSet_V2_train12k"
CACHE = OUT / "cache_V2_all"
sys.path.insert(0, str(ROOT / "scripts" / "Benchmark_ChokePoint"))

HEAD, PERSON = 1, 0
CONF = 0.45
SCEN = ["p1", "p2"]
CONDS = ["day", "night"]
BASES = ["yolo26m", "yolov8m", "yolo26s", "yolov8n", "yolo11m", "yolov10m", "yolo11s", "yolov10s"]
NIGHT_BASES = ["yolo26m", "yolov8m", "yolo26s", "yolov8n"]


def newest(pattern: str) -> Path | None:
    hits = sorted(MODELS_DIR.glob(pattern + "/weights/best.pt"))
    return hits[-1] if hits else None


def model_list() -> dict[str, Path]:
    m: dict[str, Path] = {}
    for b in NIGHT_BASES:
        for tag, pat in ((f"V1 {b}", f"{b}_V1_*"), (f"V1 {b}-night", f"{b}-night_V1_*")):
            p = newest(pat)
            if p:
                m[tag] = p
    m["V2b yolo26m (8337, tylko Person)"] = OUT / "wagi" / "V2b_best.pt"
    for b in BASES:
        p = newest(f"{b}_V2_S12000_*")
        if p:
            m[f"V2 {b}"] = p
    for b in NIGHT_BASES:
        p = newest(f"{b}-night_V2_*")
        if p:
            m[f"V2 {b}-night"] = p
    return m


def train_imgsz(weights: Path) -> int:
    args = weights.parents[1] / "args.yaml"
    if args.exists():
        for line in args.read_text(encoding="utf-8").splitlines():
            if line.startswith("imgsz:"):
                return int(line.split(":")[1])
    return 800


def build_yamls() -> dict[str, Path]:
    names = "names:\n  0: Person\n  1: Human head\n"
    old = sorted(p.name for p in (DS_OLD / "images" / "val").glob("*.jpg"))
    a = OUT / "rozlaczna_1381.yaml"
    if not a.exists():
        a.write_text(f"path: {DS_OLD.as_posix()}\ntrain: images/val\nval: images/val\n{names}", encoding="utf-8")
    full = sorted(set(old) & {p.name for p in (DS_NEW / "images" / "val").glob("*.jpg")})
    lst = OUT / "pelne_447.txt"
    lst.write_text("\n".join((DS_NEW / "images" / "val" / n).as_posix() for n in full) + "\n", encoding="utf-8")
    b = OUT / "pelne_447.yaml"
    b.write_text(f"path: {DS_NEW.as_posix()}\ntrain: {lst.as_posix()}\nval: {lst.as_posix()}\n{names}", encoding="utf-8")
    return {"OI1381": a, "OI447": b}


def chokepoint_metrics(weights: Path, ctx) -> dict:
    cfg, cb, sequences, data, YoloDetector = ctx
    det = YoloDetector(str(weights), confidence=cfg.YOLO_CONFIDENCE)
    det.load()
    r = {}
    for cond in CONDS:
        bg_frames = bg_heads = 0
        for key in SCEN:
            d = data[key]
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
            for seq, frame in d["background"]:
                _, heads = det.detect(cb.load(sequences, seq, frame, cond))
                bg_frames += 1
                bg_heads += len(heads)
        r[f"falszywe_glowy_pusta_{cond}"] = bg_heads / max(1, bg_frames)
    return r


def oi_metrics(weights: Path, yamls: dict, tag: str) -> dict:
    from ultralytics import YOLO
    px = np.linspace(0, 1, 1000)
    j = int(np.searchsorted(px, CONF))
    r = {"imgsz": train_imgsz(weights)}
    for dn, y in yamls.items():
        m = YOLO(str(weights)).val(data=str(y), imgsz=r["imgsz"], batch=16, device=0, plots=False, verbose=False,
                                   project=str(OUT / "runs_V2_all"), name=f"{tag.replace(' ', '_')}_{dn}", exist_ok=True)
        idx = list(map(int, m.box.ap_class_index))
        ih, ip = idx.index(HEAD), idx.index(PERSON)
        r[f"{dn}_P_glowy@0.45"] = float(m.box.p_curve[ih, j])
        r[f"{dn}_R_glowy@0.45"] = float(m.box.r_curve[ih, j])
        r[f"{dn}_P_osoby@0.45"] = float(m.box.p_curve[ip, j])
        r[f"{dn}_R_osoby@0.45"] = float(m.box.r_curve[ip, j])
        r[f"{dn}_AP50_glowy"] = float(m.box.ap50[ih])
        r[f"{dn}_AP50_osoby"] = float(m.box.ap50[ip])
        r[f"{dn}_mAP50_95"] = float(m.box.map)
    return r


def cpu_fps(weights: Path) -> dict:
    from ultralytics import YOLO
    img = str(ROOT / "scripts/YOLO/test.png")
    m = YOLO(str(weights))
    for _ in range(5):
        m.predict(img, imgsz=640, device="cpu", verbose=False)
    t = time.perf_counter()
    for _ in range(30):
        m.predict(img, imgsz=640, device="cpu", verbose=False)
    return {"kl_s_cpu": 30 / (time.perf_counter() - t)}


def report(rows: list[dict], n_probes: dict, n_bg: int):
    pct = lambda v: f"{100 * v:.1f}%"
    f3 = lambda v: f"{v:.3f}"
    cols = [("ChP dzień P1", "recall_glowy_p1_day", pct), ("ChP dzień P2", "recall_glowy_p2_day", pct),
            ("ChP noc P1", "recall_glowy_p1_night", pct), ("ChP noc P2", "recall_glowy_p2_night", pct),
            ("fałsz. głowy/pusta dzień", "falszywe_glowy_pusta_day", f3),
            ("fałsz. głowy/pusta noc", "falszywe_glowy_pusta_night", f3),
            ("czytelne dzień P2", "czytelne_p2_day", pct), ("czytelne noc P2", "czytelne_p2_night", pct),
            ("P głowy@0,45 (447)", "OI447_P_glowy@0.45", f3), ("R głowy@0,45 (447)", "OI447_R_glowy@0.45", f3),
            ("kl./s CPU", "kl_s_cpu", lambda v: f"{v:.1f}"),
            ("AP50 głowy (447)", "OI447_AP50_glowy", f3), ("AP50 osoby (447)", "OI447_AP50_osoby", f3),
            ("mAP50-95 (447)", "OI447_mAP50_95", f3),
            ("AP50 głowy (1381)", "OI1381_AP50_glowy", f3), ("mAP50-95 (1381)", "OI1381_mAP50_95", f3)]
    lines = ["| model | " + " | ".join(c[0] for c in cols) + " |", "|---|" + "---:|" * len(cols)]
    for r in rows:
        lines.append(f"| {r['model']} | " + " | ".join(fmt(r[k]) if k in r else "–" for _, k, fmt in cols) + " |")
    import bench_config as cfg
    txt = f"""# Porównanie modeli V1 i V2 miarami aplikacji Guardian ({datetime.now():%Y-%m-%d %H:%M})

Próg pewności YOLO = {cfg.YOLO_CONFIDENCE} (profil czułości 3), detektor `YoloDetector` aplikacji, każdy model osobno.
ChokePoint: P1 {n_probes.get('p1')} próbek, P2 {n_probes.get('p2')} próbek, noc = `DEFAULT_NIGHT`, puste klatki: {n_bg} na warunek.
Czytelny wycinek: min. bok ramki głowy ≥ {cfg.MIN_FACE_SIZE} px.
Open Images (rozmiar wejścia jak w treningu modelu): `1381` = Person&Head_DataSet_V2/images/val (rozłączne z treningiem
wszystkich modeli; etykiety tylko klasy „Person”, więc mężczyźni/kobiety bez ramki liczą się jako fałszywe detekcje),
`447` = podzbiór 1381 z kompletnymi etykietami osób (Man/Woman/Boy/Girl → Person). Główne miary OI: zbiór 447.
kl./s CPU: test.png, 640 px. Pełne liczby: `wyniki_aplikacja_V2_all.csv`.

{chr(10).join(lines)}
"""
    (OUT / "RAPORT_V2.md").write_text(txt, encoding="utf-8")
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="tylko lista modeli i zbiorow, bez ladowania modeli")
    args = ap.parse_args()
    models = model_list()
    yamls = build_yamls()
    print("Modele:")
    for k, v in models.items():
        print(f"  {k:36s} {v.relative_to(ROOT) if v.is_relative_to(ROOT) else v}")
    print("Zbiory:", {k: str(v) for k, v in yamls.items()}, "| pelne:",
          len((OUT / "pelne_447.txt").read_text(encoding="utf-8").splitlines()))
    if args.dry_run:
        return
    import bench_config as cfg
    import component_benchmark as cb
    from chokepoint import discover
    from ai.yolo_detector import YoloDetector
    sequences, _ = discover(cfg.DATASET_DIR)
    data = {k: cb.collect_items(sequences, cfg.SCENARIOS[k], 4, cfg.BASE_SEED) for k in SCEN}
    ctx = (cfg, cb, sequences, data, YoloDetector)
    CACHE.mkdir(exist_ok=True)
    rows = []
    for tag, w in models.items():
        cf = CACHE / (tag.replace(" ", "_").replace("(", "").replace(")", "").replace(",", "") + ".json")
        if cf.exists():
            row = json.loads(cf.read_text(encoding="utf-8"))
        else:
            t0 = time.time()
            print(f"=== {tag}", flush=True)
            row = {"model": tag, "wagi": str(w)}
            row.update(chokepoint_metrics(w, ctx))
            row.update(oi_metrics(w, yamls, tag))
            row.update(cpu_fps(w))
            row["czas_s"] = round(time.time() - t0)
            cf.write_text(json.dumps(row, ensure_ascii=False, indent=1), encoding="utf-8")
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        rows.append(row)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / "wyniki_aplikacja_V2_all.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    report(rows, {k: len(data[k]["probes"]) for k in SCEN}, sum(len(data[k]["background"]) for k in SCEN))


if __name__ == "__main__":
    main()
