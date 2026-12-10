"""Generuje YOLO_Training_V2.ipynb: trening dzienny 8 modeli na zbiorze Person&Head V2 (Open Images train/validation).

    python scripts/YOLO/notebooks_src/build_day_training_v2.py

Różnice względem YOLO_Training_Blackwell.ipynb (V1):
  * zbiór eksportowany do NOWEGO, pustego folderu (Person&Head_DataSet_V2) — w V1 eksport dopisywał pliki do
    folderu z wcześniejszych eksportów, przez co 1 461 zdjęć walidacyjnych było też w treningu,
  * kontrola MD5: trening przerywa się, jeśli jakiekolwiek zdjęcie jest w obu podziałach,
  * zapis list train/val (odtwarzalność),
  * parametry treningu identyczne z V1 (args.yaml), zebrane w jednej komórce konfiguracji,
  * każdy model ma własną komórkę; przerwany trening wznawia się od last.pt; wynik trafia do models/YOLO/<nazwa>,
  * na końcu tabela walidacji wszystkich modeli (CSV).
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

YOLO_DIR = Path(__file__).resolve().parents[1]
OUT = YOLO_DIR / "YOLO_Training_V2.ipynb"


def md(text):
    return nbf.v4.new_markdown_cell(text.strip("\n"))


def code(text):
    return nbf.v4.new_code_cell(text.strip("\n"))


CELLS = [
    md("""
# Trening YOLO (dzień), wersja 2

Trening ośmiu modeli, jak w V1: czterech modeli aplikacji (YOLO26m, YOLOv8m, YOLO26s, YOLOv8n) i czterech
modeli tylko do porównania (YOLO11m, YOLOv10m, YOLO11s, YOLOv10s) na zbiorze Person&Head z Open Images V7,
z **tymi samymi parametrami treningu co w V1** (`YOLO_Training_Blackwell.ipynb`, sprawdzone w `args.yaml`).
Zmienił się zbiór: trening pochodzi z podziału train Open Images (12 000 zdjęć), walidacja z oficjalnego podziału
validation, i w obu są tylko zdjęcia z opisanymi obiema klasami, bez ramek grupowych. Przed treningiem
sprawdzane jest, czy żadne zdjęcie (suma MD5) nie występuje jednocześnie w treningu i walidacji.

Jak używać:
1. Zawsze uruchom komórki 1–4 (importy, konfiguracja, zbiór, kontrola). Zbiór buduje się tylko za pierwszym razem.
2. Potem uruchom komórkę jednego modelu. Każdy model ma własną komórkę.
3. Trening można przerwać (Interrupt). Ponowne uruchomienie tej samej komórki wznawia go od ostatniej epoki
   (`last.pt`). Model już wytrenowany jest pomijany.

Drugi etap, dotrenowanie na noc, jest w `YOLO_Night_FineTuning_V2.ipynb`.
"""),
    md("1. Imports and hardware test"),
    code('''
import os, json, shutil, hashlib
from pathlib import Path

import pandas as pd
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path.cwd().parents[1]                       # real-time-alaysis-research/
print(f"GPU is ready: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
'''),
    md("""
2. Global configuration

Zbiór: trening z podziału **train** Open Images V7, walidacja z oficjalnego podziału **validation**
(Open Images gwarantuje, że podziały się nie pokrywają). Parametry treningu jak w V1 (`args.yaml`): YOLO26m i YOLOv8m 800 px, batch 16, 150 epok; YOLO26s 640 px, batch 32,
150 epok; YOLOv8n 640 px, batch 16, 100 epok. Modele tylko do porównania: YOLO11m i YOLOv10m 800 px, batch 16,
150 epok; YOLO11s 640 px, batch 32, 150 epok; YOLOv10s 640 px, batch 32, 100 epok. Wspólne: patience 15, seed 0, optymalizator `auto`,
augmentacja degrees 15, fliplr 0,5, hsv_v 0,4, translate 0,1 (reszta domyślna).
"""),
    code('''
#dataset variables
DATASET_VERSION = 2
DATASET_DIR = PROJECT_ROOT / "datasets" / f"Person&Head_DataSet_V{DATASET_VERSION}_train12k"   # nowy, osobny folder
# (Person&Head_DataSet_V2 bez sufiksu to wcześniejszy wariant: 8 000 zdjęć z podziału validation, modele *_V2_S10000_*)
FORCE_REBUILD = False         # True = usuń DATASET_DIR i wyeksportuj od nowa
CLASSES = ["Person", "Human head"]
NUMBER_OF_SAMPLES = 12000     # zdjęć treningowych z podziału train Open Images (V1: 8 000 z podziału validation)
NUMBER_OF_VAL_SAMPLES = None  # None = wszystkie pasujące zdjęcia z oficjalnego podziału validation
REQUIRE_BOTH_CLASSES = True   # tylko zdjęcia z ramkami obu klas (mniej brakujących etykiet)
DROP_GROUP_BOXES = True       # odrzuć zdjęcia z ramkami grupowymi (IsGroupOf: jedna ramka na kilka osób)
# Open Images opisuje ludzi głównie klasami Man/Woman/Boy/Girl, a „Person” tylko wtedy, gdy nie da się ich określić.
# Zdjęć z „Person” i „Human head” jest w podziale train tylko ok. 8 300, więc pobieramy też podklasy osób
# i zamieniamy je na Person (ok. 43 000 zdjęć train i 3 000 validation z kompletnymi osobami i głowami).
SOURCE_CLASSES = ["Person", "Man", "Woman", "Boy", "Girl", "Human head"]
PERSON_ALIASES = {"Man": "Person", "Woman": "Person", "Boy": "Person", "Girl": "Person"}
SPLIT_SEED = 42

#train variables (wspólne, jak w V1)
VERSION = 2
PATIENCE = 15
WORKERS = 4
DEVICE = 0
AUGMENT = dict(degrees=15.0, flipud=0.0, fliplr=0.5, hsv_v=0.4, translate=0.1)

#models (jak w V1)
MODELS = {
    "yolo26m": dict(weights="yolo26m.pt", img=800, batch=16, epochs=150),
    "yolov8m": dict(weights="yolov8m.pt", img=800, batch=16, epochs=150),
    "yolo26s": dict(weights="yolo26s.pt", img=640, batch=32, epochs=150),
    "yolov8n": dict(weights="yolov8n.pt", img=640, batch=16, epochs=100),
    #pozostałe modele porównania (nie ma ich w aplikacji)
    "yolo11m": dict(weights="yolo11m.pt", img=800, batch=16, epochs=150),
    "yolov10m": dict(weights="yolov10m.pt", img=800, batch=16, epochs=150),
    "yolo11s": dict(weights="yolo11s.pt", img=640, batch=32, epochs=150),
    "yolov10s": dict(weights="yolov10s.pt", img=640, batch=32, epochs=100),
}

MODELS_DIR = PROJECT_ROOT / "models" / "YOLO"
RUNS_DIR = Path.cwd() / "runs" / "detect"
YAML_PATH = DATASET_DIR / "dataset.yaml"

def run_name(key):
    c = MODELS[key]
    return f"{key}_V{VERSION}_S{NUMBER_OF_SAMPLES}_E{c['epochs']}_IMG{c['img']}"

for k in MODELS:
    print(k, "→", run_name(k), "| batch", MODELS[k]["batch"])
'''),
    md("""
3. Dataset: download from Open Images (train → trening, validation → walidacja) and export (only the first time)

Zdjęcia są wybierane z pliku adnotacji Open Images (`detections.csv`, FiftyOne pobiera go przy pierwszym użyciu):
ramka Human head i ramka dowolnej klasy osoby (Person, Man, Woman, Boy, Girl) na tym samym zdjęciu
(`REQUIRE_BOTH_CLASSES`) i brak ramek grupowych wśród tych klas (`DROP_GROUP_BOXES`). Z listy losowane jest
`NUMBER_OF_SAMPLES` zdjęć (seed `SPLIT_SEED`) i tylko one są pobierane. Man/Woman/Boy/Girl stają się klasą Person.
Gdy folder już jest (jest w nim `splits/licznosci.json`), komórka nic nie robi. Listy zdjęć obu podziałów są w `splits/`, a liczności w `splits/licznosci.json`.
"""),
    code('''
if FORCE_REBUILD and DATASET_DIR.exists():
    shutil.rmtree(DATASET_DIR)

if (DATASET_DIR / "splits" / "licznosci.json").exists():
    print("Zbiór już jest:", DATASET_DIR)
    print((DATASET_DIR / "splits" / "licznosci.json").read_text(encoding="utf-8"))
else:
    import fiftyone as fo
    import fiftyone.zoo as foz
    from fiftyone import ViewField as F
    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)            # niedokończony eksport

    OI_DIR = Path(fo.config.dataset_zoo_dir) / "open-images-v7"

    def select_ids(split, n):
        """ID zdjęć z głową i osobą (dowolna klasa osoby), bez ramek grupowych; losowanie n z seedem."""
        csv_path = OI_DIR / split / "labels" / "detections.csv"
        cls_path = OI_DIR / split / "metadata" / "classes.csv"
        if not csv_path.exists() or not cls_path.exists():
            raise FileNotFoundError(f"Brak adnotacji Open Images: {csv_path}. Pobierz je raz, np. "
                                    f"foz.load_zoo_dataset('open-images-v7', split='{split}', label_types=['detections'], max_samples=1)")
        names = pd.read_csv(cls_path, header=None, names=["mid", "name"])
        mid2name = {m: c for m, c in zip(names.mid, names.name) if c in SOURCE_CLASSES}
        parts = []
        for chunk in pd.read_csv(csv_path, usecols=["ImageID", "LabelName", "IsGroupOf"], chunksize=5_000_000):
            parts.append(chunk[chunk.LabelName.isin(mid2name)])
        d = pd.concat(parts)
        d["cls"] = d.LabelName.map(mid2name).replace(PERSON_ALIASES)
        heads, persons = set(d.ImageID[d.cls == "Human head"]), set(d.ImageID[d.cls == "Person"])
        ids = (heads & persons) if REQUIRE_BOTH_CLASSES else (heads | persons)
        unknown = set()
        if DROP_GROUP_BOXES:
            ids -= set(d.ImageID[d.IsGroupOf == 1])
            unknown = set(d.ImageID[d.IsGroupOf == -1])   # IsGroupOf = -1 (nieznane): FiftyOne czyta to jako True
        # kolejność losowa z seedem; jej początek jest taki sam jak dawne sample(n), więc pobrane zdjęcia zostają w użyciu
        order = list(pd.Series(sorted(ids)).sample(frac=1, random_state=SPLIT_SEED))
        stats = {"pasujace_w_OI": len(ids - unknown)}
        if n is not None:
            stats["odrzucone_IsGroupOf_-1"] = sum(1 for i in order[:n] if i in unknown)
        order = [i for i in order if i not in unknown]
        if n is not None:
            if len(order) < n:
                raise RuntimeError(f"{split}: pasujących zdjęć {len(order)} < {n}; zmniejsz NUMBER_OF_SAMPLES")
            order = order[:n]
        return sorted(order), stats

    def load_split(split, n):
        ids, stats = select_ids(split, n)
        ds = foz.load_zoo_dataset(
            "open-images-v7", split=split, label_types=["detections"], classes=SOURCE_CLASSES,
            only_matching=True,                # tylko ramki klas osób i głowy
            image_ids=ids,                     # dokładnie wylosowane zdjęcia
            dataset_name=f"person_head_v{DATASET_VERSION}_{split}",
            drop_existing_dataset=True)       # nie używaj zapisanego wcześniej zbioru FiftyOne o tej nazwie
        field = next(iter(ds.get_field_schema(embedded_doc_type=fo.Detections)))   # pole z ramkami
        raw = ds.count_values(f"{field}.detections.label")
        for alias in PERSON_ALIASES:
            stats[f"ramki_{alias}_jako_Person"] = int(raw.get(alias, 0))
        view = ds.map_labels(field, PERSON_ALIASES).filter_labels(field, F("label").is_in(CLASSES), only_matches=False)
        if REQUIRE_BOTH_CLASSES:
            for c in CLASSES:
                view = view.match(F(f"{field}.detections").filter(F("label") == c).length() > 0)
        if DROP_GROUP_BOXES:
            view = view.match(F(f"{field}.detections").filter(F("IsGroupOf") == True).length() == 0)
        stats.update({"pobrano": len(ds), "uzyte": len(view)})
        if n is not None and len(view) < n:
            raise RuntimeError(f"{split}: po filtrach {len(view)} < {n} (pobrano {len(ds)})")
        for c in CLASSES:
            stats[f"ramki_{c}"] = int(view.count_values(f"{field}.detections.label").get(c, 0))
        print(split, stats)
        return view, field, stats

    train_view, field, st_train = load_split("train", NUMBER_OF_SAMPLES)
    val_view, _, st_val = load_split("validation", NUMBER_OF_VAL_SAMPLES)

    for split, view in (("train", train_view), ("val", val_view)):
        view.export(export_dir=str(DATASET_DIR), dataset_type=fo.types.YOLOv5Dataset, label_field=field,
                    classes=CLASSES, split=split)
    (DATASET_DIR / "splits").mkdir(exist_ok=True)
    for split, view in (("train", train_view), ("val", val_view)):
        names = sorted(Path(p).name for p in view.values("filepath"))
        (DATASET_DIR / "splits" / f"{split}.txt").write_text("\\n".join(names), encoding="utf-8")
    (DATASET_DIR / "splits" / "licznosci.json").write_text(
        json.dumps({"train": st_train, "val": st_val}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Wyeksportowano:", DATASET_DIR)
'''),
    md("""
4. Leak check: no image may be in both train and val

Porównanie sum MD5 plików (ok. 1 min). Przy jakimkolwiek wspólnym zdjęciu albo pliku spoza eksportu
notatnik zatrzymuje się przed treningiem. Komórka definiuje też funkcję `train_model`.
"""),
    code('''
def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()

hashes = {}
for split in ["train", "val"]:
    files = sorted((DATASET_DIR / "images" / split).glob("*.jpg"))
    hashes[split] = {md5(p): p.name for p in files}
    expected = (DATASET_DIR / "splits" / f"{split}.txt").read_text(encoding="utf-8").split()
    print(f"{split}: {len(files)} plików, {len(hashes[split])} unikalnych, oczekiwano {len(expected)}")
    assert len(files) == len(expected), f"{split}: w folderze są pliki spoza eksportu — ustaw FORCE_REBUILD = True"
shared = set(hashes["train"]) & set(hashes["val"])
print("wspólne zdjęcia train/val:", len(shared))
assert not shared, f"{len(shared)} zdjęć jest w obu podziałach, np. {[hashes['val'][h] for h in list(shared)[:5]]}"


def train_model(key):
    """Trenuje jeden model; wznawia przerwany trening; kopiuje wynik do models/YOLO/<nazwa>."""
    c, name = MODELS[key], run_name(key)
    target, run_dir = MODELS_DIR / name, RUNS_DIR / name
    if (target / "weights" / "best.pt").exists():
        print(f"{key}: już wytrenowany → {target}")
        return target / "weights" / "best.pt"
    last = run_dir / "weights" / "last.pt"
    if last.exists():
        print(f"{key}: wznawiam przerwany trening od {last}")
        YOLO(str(last)).train(resume=True)
    else:
        YOLO(c["weights"]).train(
            data=str(YAML_PATH),
            epochs=c["epochs"],
            imgsz=c["img"],
            batch=c["batch"],
            device=DEVICE,
            workers=WORKERS,
            project=str(RUNS_DIR),
            name=name,
            exist_ok=True,
            patience=PATIENCE,
            **AUGMENT,
        )
    #copy to models/YOLO (same layout as V1: args.yaml, results.csv, weights/)
    (target / "weights").mkdir(parents=True, exist_ok=True)
    for f in ("args.yaml", "results.csv", "results.png"):
        if (run_dir / f).exists():
            shutil.copyfile(run_dir / f, target / f)
    for f in ("best.pt", "last.pt"):
        if (run_dir / "weights" / f).exists():
            shutil.copyfile(run_dir / "weights" / f, target / "weights" / f)
    torch.cuda.empty_cache()
    print(f"{key}: gotowe → {target}")
    return target / "weights" / "best.pt"
'''),
    md("5a. Train YOLO26m (800 px, batch 16, 150 epok) — model domyślny aplikacji"),
    code('train_model("yolo26m")'),
    md("5b. Train YOLOv8m (800 px, batch 16, 150 epok)"),
    code('train_model("yolov8m")'),
    md("5c. Train YOLO26s (640 px, batch 32, 150 epok)"),
    code('train_model("yolo26s")'),
    md("5d. Train YOLOv8n (640 px, batch 16, 100 epok)"),
    code('train_model("yolov8n")'),
    md("""
Pozostałe modele porównania (nie ma ich w aplikacji, potrzebne do tabeli i wykresów w rozdziale 5)
"""),
    md("5e. Train YOLO11m (800 px, batch 16, 150 epok)"),
    code('train_model("yolo11m")'),
    md("5f. Train YOLOv10m (800 px, batch 16, 150 epok)"),
    code('train_model("yolov10m")'),
    md("5g. Train YOLO11s (640 px, batch 32, 150 epok)"),
    code('train_model("yolo11s")'),
    md("5h. Train YOLOv10s (640 px, batch 32, 100 epok)"),
    code('train_model("yolov10s")'),
    md("6. Quick check of all trained models on the validation set (pełne statystyki i wykresy: `YOLO_Summary_Of_Results_V2.ipynb`)"),
    code('''
rows = []
for key in MODELS:
    weights = MODELS_DIR / run_name(key) / "weights" / "best.pt"
    if not weights.exists():
        print(f"{key}: jeszcze nie wytrenowany — pomijam")
        continue
    m = YOLO(str(weights)).val(data=str(YAML_PATH), imgsz=MODELS[key]["img"], batch=MODELS[key]["batch"],
                               device=DEVICE, plots=False, verbose=False,
                               project=str(RUNS_DIR), name=f"val_{run_name(key)}", exist_ok=True)
    p, r = m.box.mp, m.box.mr
    rows.append({"model": key, "mAP50": m.box.map50, "mAP50-95": m.box.map, "P": p, "R": r,
                 "F1": 2 * p * r / (p + r) if p + r else 0.0,
                 "epoki": len(pd.read_csv(weights.parents[1] / "results.csv"))})
summary = pd.DataFrame(rows).sort_values("mAP50", ascending=False)
summary.to_csv(MODELS_DIR / f"walidacja_V{VERSION}.csv", index=False)
display(summary.round(4))
'''),
    md("""
7. Free GPU memory

Jupyter nie zamyka kernela po Run All, więc PyTorch dalej trzyma pamięć karty. Ta komórka zwalnia, ile się da;
całą pamięć zwalnia dopiero zamknięcie kernela (Shutdown / Restart).
"""),
    code('''
import gc
for _name in ("m", "model", "summary"):
    globals().pop(_name, None)
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    print(f"GPU: zajęte przez ten kernel {torch.cuda.memory_reserved() / 2**20:.0f} MiB")
'''),
]

def main():
    nb = nbf.v4.new_notebook(cells=CELLS, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11.9"}})
    nbf.validate(nb)
    nbf.write(nb, OUT)
    print("zapisano", OUT)


if __name__ == "__main__":
    main()
