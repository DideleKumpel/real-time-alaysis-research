"""Porownanie YOLO26m V1 / V2a / V2b na tych samych zbiorach oceny.

Uruchomienie (z dowolnego katalogu):
    python scripts/YOLO/output/porownanie_V1_V2_2026-12-09/porownaj.py

Wszystkie pliki wynikowe trafiaja do folderu tego skryptu.
Wagi V2b sa kopiowane (migawka) do folderu wynikow, zeby ocena nie czytala
pliku, ktory trwajacy trening moze w tym czasie nadpisac.
"""
from __future__ import annotations

import csv
import hashlib
import shutil
from datetime import datetime
from pathlib import Path

import torch
from ultralytics import YOLO

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
DS = ROOT / "datasets" / "Person&Head_DataSet_V2"
DS12 = ROOT / "datasets" / "Person&Head_DataSet_V2_train12k"
NAMES = {0: "Person", 1: "Human head"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def first_existing(*paths: Path) -> Path:
    for p in paths:
        if p.exists():
            return p
    raise FileNotFoundError(" | ".join(str(p) for p in paths))


def snapshot(src: Path, tag: str) -> Path:
    dst = OUT / "wagi" / f"{tag}_best.pt"
    dst.parent.mkdir(exist_ok=True)
    shutil.copy2(src, dst)
    return dst


MODELS = {
    "V1": first_existing(ROOT / "models/YOLO/yolo26m_V1_S10000_E150_IMG800/weights/best.pt"),
    "V2a": first_existing(
        ROOT / "models/YOLO/yolo26m_V2_S10000_E150_IMG800/weights/best.pt",
        ROOT / "scripts/YOLO/runs/detect/yolo26m_V2_S10000_E150_IMG800/weights/best.pt",
    ),
    "V2b": first_existing(
        ROOT / "scripts/YOLO/runs/detect/yolo26m_V2_S12000_E150_IMG800/weights/best.pt",
        ROOT / "models/YOLO/yolo26m_V2_S12000_E150_IMG800/weights/best.pt",
    ),
}
MODEL_SRC = dict(MODELS)
MODELS["V2b"] = snapshot(MODELS["V2b"], "V2b")


def yaml_text(train: str, val: str) -> str:
    names = "\n".join(f"  {k}: {v}" for k, v in NAMES.items())
    return f"path: {DS.as_posix()}\ntrain: {train}\nval: {val}\nnames:\n{names}\n"


def build_datasets() -> dict[str, Path]:
    val_dir = DS / "images" / "val"
    # a) cale images/val
    ya = OUT / "rozlaczna_1381.yaml"
    ya.write_text(yaml_text("images/val", "images/val"), encoding="utf-8")
    # b) tylko zdjecia z obiema klasami
    both = []
    for img in sorted(val_dir.iterdir()):
        if img.suffix.lower() not in IMG_EXT:
            continue
        lab = DS / "labels" / "val" / (img.stem + ".txt")
        if not lab.exists():
            continue
        cls = {ln.split()[0] for ln in lab.read_text(encoding="utf-8").splitlines() if ln.strip()}
        if {"0", "1"} <= cls:
            both.append(img.as_posix())
    lst = OUT / "obie_klasy.txt"
    lst.write_text("\n".join(both) + "\n", encoding="utf-8")
    yb = OUT / "obie_klasy.yaml"
    yb.write_text(yaml_text(lst.as_posix(), lst.as_posix()), encoding="utf-8")
    return {"rozlaczna_1381": ya, "obie_klasy": yb, "nowa_walidacja": DS12 / "dataset.yaml"}


def md5(p: Path) -> str:
    h = hashlib.md5()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def overlap_check() -> dict:
    a = [p for p in (DS / "images" / "val").iterdir() if p.suffix.lower() in IMG_EXT]
    t = [p for p in (DS12 / "images" / "train").iterdir() if p.suffix.lower() in IMG_EXT]
    by_name = len({p.name for p in a} & {p.name for p in t})
    by_stem = len({p.stem for p in a} & {p.stem for p in t})
    by_md5 = len({md5(p) for p in a} & {md5(p) for p in t})
    return {"n_val": len(a), "n_train12k": len(t), "name": by_name, "stem": by_stem, "md5": by_md5}


def run_val(model_path: Path, data: Path, name: str, batch: int):
    m = YOLO(str(model_path))
    return m.val(data=str(data), split="val", imgsz=800, batch=batch, device=0, plots=False,
                 verbose=False, project=str(OUT / "runs"), name=name, exist_ok=True)


def evaluate(model_path: Path, data: Path, name: str):
    try:
        return run_val(model_path, data, name, 16), 16
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return run_val(model_path, data, name, 4), 4


def ap50_per_class(m) -> dict[int, float]:
    out = {}
    for i, c in enumerate(m.box.ap_class_index):
        out[int(c)] = float(m.box.ap50[i])
    return out


def main():
    started = datetime.now()
    datasets = build_datasets()
    rows = []
    for mtag, mpath in MODELS.items():
        for dtag, dpath in datasets.items():
            name = f"{mtag}_{dtag}"
            print(f"=== {name} ===", flush=True)
            m, b = evaluate(mpath, dpath, name)
            ap = ap50_per_class(m)
            rows.append({
                "model": mtag, "zbior": dtag, "n_zdjec": int(m.seen) if hasattr(m, "seen") else "",
                "mAP50": round(float(m.box.map50), 4), "mAP50_95": round(float(m.box.map), 4),
                "P": round(float(m.box.mp), 4), "R": round(float(m.box.mr), 4),
                "AP50_Person": round(ap.get(0, float("nan")), 4),
                "AP50_Head": round(ap.get(1, float("nan")), 4), "batch": b,
            })
            print(rows[-1], flush=True)

    with (OUT / "wyniki.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    ov = overlap_check()
    n_both = sum(1 for _ in (OUT / "obie_klasy.txt").read_text(encoding="utf-8").splitlines() if _)

    hdr = "| model | zbior | n | mAP50 | mAP50-95 | P | R | AP50 Person | AP50 Head |"
    sep = "|---|---|---:|---:|---:|---:|---:|---:|---:|"
    lines = [hdr, sep] + [
        f"| {r['model']} | {r['zbior']} | {r['n_zdjec']} | {r['mAP50']:.3f} | {r['mAP50_95']:.3f} | "
        f"{r['P']:.3f} | {r['R']:.3f} | {r['AP50_Person']:.3f} | {r['AP50_Head']:.3f} |" for r in rows
    ]
    table = "\n".join(lines)
    v2b_src = MODEL_SRC["V2b"]
    rep = f"""# Porownanie YOLO26m V1 / V2a / V2b ({started:%Y-%m-%d %H:%M})

Parametry oceny: imgsz=800, conf/iou domyslne ultralytics (val), device=0.

## Modele
- V1: `{MODEL_SRC['V1'].relative_to(ROOT).as_posix()}`
- V2a: `{MODEL_SRC['V2a'].relative_to(ROOT).as_posix()}`
- V2b: `{v2b_src.relative_to(ROOT).as_posix()}` (migawka z {datetime.fromtimestamp(v2b_src.stat().st_mtime):%Y-%m-%d %H:%M}, skopiowana do `wagi/V2b_best.pt`)

## Zbiory oceny
- rozlaczna_1381: caly `Person&Head_DataSet_V2/images/val` ({ov['n_val']} zdjec, rozlaczne z treningiem V1 i V2a)
- obie_klasy: podzbior powyzszego, tylko zdjecia z etykietami obu klas ({n_both} zdjec)
- nowa_walidacja: `Person&Head_DataSet_V2_train12k` split val

## Wyniki
{table}

## Kontrola przecieku: rozlaczna_1381 vs train12k/images/train ({ov['n_train12k']} zdjec)
- wspolne nazwy plikow: {ov['name']}
- wspolne nazwy bez rozszerzenia: {ov['stem']}
- wspolne MD5: {ov['md5']}
"""
    (OUT / "RAPORT.md").write_text(rep, encoding="utf-8")
    print("\n" + table)
    print(f"\nPrzeciek do train12k: nazwa={ov['name']} stem={ov['stem']} md5={ov['md5']}")


if __name__ == "__main__":
    main()
