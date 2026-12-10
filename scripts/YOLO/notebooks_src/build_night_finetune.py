"""Generuje notatniki fine-tuningu YOLO na obrazach nocnych — jeden na model z preselekcji benchmarku.

    python scripts/YOLO/notebooks_src/build_night_finetune.py yolov8m      # YOLO_Night_FineTuning_yolov8m.ipynb
    python scripts/YOLO/notebooks_src/build_night_finetune.py yolo26s+yolov8n   # dwa modele w jednym notatniku
    python scripts/YOLO/notebooks_src/build_night_finetune.py              # wszystkie profile

Profile (PROFILES) różnią się modelem bazowym, rozdzielczością i opisem wyników z benchmarku ChokePoint;
komórki są wspólne. Model yolo26m (pierwszy) ma notatnik YOLO_Night_FineTuning.ipynb.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

YOLO_DIR = Path(__file__).resolve().parents[1]

# Preselekcja benchmarku ChokePoint (komponenty_2026-11-16_2154), w kolejności recall głowy w symulowanej nocy.
# recall: (dzień P1, dzień P2, noc P1, noc P2)
PROFILES = {
    "yolo26m": dict(run="yolo26m_V1_S10000_E150_IMG800", img=800, batch=16, recall=(95.8, 82.3, 18.0, 27.4),
                    notebook="YOLO_Night_FineTuning.ipynb",
                    why="najlepszy recall głowy w nocy i łącznie w dzień — domyślny model aplikacji"),
    "yolov8m": dict(run="yolov8m_V1_S10000_E150_IMG800", img=800, batch=16, recall=(94.8, 71.4, 9.6, 3.4),
                    notebook="YOLO_Night_FineTuning_yolov8m.ipynb", set_night=True,
                    why="najlepsze mAP@0.5 w treningu (0,778) i najlepsza precyzja głowy w dzień (P1 98,6%, F1 96,7%), "
                        "ale w nocy wykrywa głowę rzadko"),
    "yolov8n": dict(run="yolov8n_V1_S10000_E100_IMG640", img=640, batch=16, recall=(73.4, 57.5, 6.1, 11.0),
                    notebook="YOLO_Night_FineTuning_yolov8n.ipynb",
                    why="najszybszy (53 kl./s na CPU) — kandydat na stacje bez karty graficznej"),
    "yolo26s": dict(run="yolo26s_V1_S10000_E150_IMG640", img=640, batch=32, recall=(82.8, 51.8, 1.6, 3.9),
                    notebook="YOLO_Night_FineTuning_yolo26s.ipynb",
                    why="najlepszy kompromis szybkość / jakość (to ten sam plik co Guardian.Desktop/models/best.pt)"),
}


def md(text):
    return nbf.v4.new_markdown_cell(text.strip("\n"))


def code(text):
    return nbf.v4.new_code_cell(text.strip("\n"))


CELLS = [
    md("""
# Fine-tuning YOLO do pracy w nocy

Punkt wyjścia: **@@NAME@@** (`models/YOLO/@@RUN@@`) — @@WHY@@.
Recall głowy w benchmarku ChokePoint: dzień @@R_DAY@@, symulowana noc @@R_NIGHT@@@@R_NOTE@@.

Plan:
1. z obrazów Person&Head (Open Images) robimy ich **nocne wersje** tą samą fizyką co benchmark (`night.py`:
   mało światła, tryb IR, szum, AGC, rozmycie, JPEG), ale z **losowanymi parametrami** dla każdego zdjęcia,
   żeby model nie nauczył się jednego, konkretnego wyglądu nocy,
2. dotrenowujemy model na mieszance dzień + noc (dzień zostaje, żeby model nie zapomniał dnia),
3. porównujemy model bazowy i dotrenowany na walidacji dziennej i nocnej oraz na ChokePoint (zbiór, którego
   model nie widział w treningu),
4. eksportujemy wynik do `models/YOLO/` — aplikacja pokaże go w „Ustawieniach” jako model nocny.

Ramki (etykiety) się nie zmieniają: symulacja nocy zmienia tylko piksele, nie geometrię.
"""),
    md("Imports and hardware test"),
    code('''
import os, sys, json, shutil, time, zlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from ultralytics import YOLO

PROJECT_ROOT = Path.cwd().parents[1]                       # real-time-alaysis-research/
BENCH_DIR = PROJECT_ROOT / "scripts" / "Benchmark_ChokePoint"
sys.path.insert(0, str(BENCH_DIR))                          # night.py (ta sama symulacja co w benchmarku)
from night import NightParams, DEFAULT_NIGHT, simulate_night

#hardware test
print(f"GPU is ready: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
'''),
    md("Data paths"),
    code('''
DAY_DATASET = PROJECT_ROOT / "datasets" / "@@DAY_DS@@"          # ten sam zbiór co w @@DAY_NB@@
NIGHT_DATASET = PROJECT_ROOT / "datasets" / "@@NIGHT_DS@@"           # tu trafią nocne wersje zdjęć
BASE_RUN = PROJECT_ROOT / "models" / "YOLO" / "@@RUN@@"
BASE_MODEL = BASE_RUN / "weights" / "best.pt"
RUNS_DIR = Path.cwd() / "runs" / "detect"

for p in (DAY_DATASET / "images" / "train", DAY_DATASET / "images" / "val", BASE_MODEL):
    print(("OK   " if p.exists() else "BRAK ") + str(p))
print("train:", len(list((DAY_DATASET / "images" / "train").glob("*.jpg"))),
      "val:", len(list((DAY_DATASET / "images" / "val").glob("*.jpg"))))
'''),
    md("Global configuration"),
    code('''
#night data variables
NIGHT_COPIES_TRAIN = 1        # ile nocnych wersji każdego zdjęcia treningowego (1 = dzień:noc 1:1)
NIGHT_SEED = 7                # inne niż w benchmarku (2026+), żeby szum nie był identyczny
GRAYSCALE_PROB = 0.85         # część kamer w nocy zostaje w kolorze (słabe światło bez IR)

#train variables (fine-tuning: mniej epok i mniejszy learning rate niż trening od zera)
EPOCHS = 40
BATCH = @@BATCH@@
WORKERS = 4
IMG_SIZE = @@IMG@@                # tak jak model bazowy @@NAME@@
PATIENCE = 10
LR0 = 0.0005                  # AdamW; za duży LR „rozjedzie” to, czego model nauczył się w dzień
LRF = 0.1
FREEZE = 0                    # np. 10 = zamrożony backbone (szybciej, mniejsze ryzyko zapomnienia dnia)

VERSION = @@VERSION@@
NUMBER_OF_SAMPLES = len(list((DAY_DATASET / "images" / "train").glob("*.jpg"))) + \\
                    len(list((DAY_DATASET / "images" / "val").glob("*.jpg")))
# "@@NAME@@-night" jako pierwszy człon nazwy: benchmark i aplikacja rozpoznają model po nazwie folderu
MODEL_NAME = f"@@NAME@@-night_V{VERSION}_S{NUMBER_OF_SAMPLES}_E{EPOCHS}_IMG{IMG_SIZE}_B{BATCH}"
print(MODEL_NAME)
'''),
    md("""
Losowe parametry nocy

Każde zdjęcie dostaje własne parametry z przedziałów wokół wartości z benchmarku (`DEFAULT_NIGHT`).
Parametry benchmarku mieszczą się w tych przedziałach, więc model zobaczy też taką noc, jaka jest w teście —
dlatego ostateczna ocena jest robiona na ChokePoint (inne osoby, inna kamera, inne tło niż w treningu).
"""),
    code('''
def random_night_params(rng: np.random.Generator) -> NightParams:
    return NightParams(
        brightness=float(rng.uniform(0.06, 0.40)),
        gamma=float(rng.uniform(1.0, 1.6)),
        grayscale=bool(rng.random() < GRAYSCALE_PROB),
        photon_scale=float(rng.uniform(20.0, 140.0)),
        read_noise_sigma=float(rng.uniform(0.5, 4.0)),
        agc_target_mean=float(rng.uniform(0.18, 0.42)),
        agc_max_gain=float(rng.uniform(2.0, 8.0)),
        blur_kernel=int(rng.choice([0, 3, 3, 5])),
        jpeg_quality=int(rng.integers(30, 85)),
    )

print("benchmark:", DEFAULT_NIGHT)
rng = np.random.default_rng(0)
print("przykład: ", random_night_params(rng))
'''),
    md("Preview: day vs random nights"),
    code('''
samples = sorted((DAY_DATASET / "images" / "val").glob("*.jpg"))[:3]
rng = np.random.default_rng(NIGHT_SEED)
fig, axes = plt.subplots(len(samples), 4, figsize=(18, 4 * len(samples)))
for row, path in zip(axes, samples):
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    views = [("dzień", img), ("noc z benchmarku", simulate_night(img, 0, DEFAULT_NIGHT))]
    views += [(f"losowa noc {i + 1}", simulate_night(img, i, random_night_params(rng))) for i in range(2)]
    for ax, (title, im) in zip(row, views):
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); ax.set_title(title); ax.axis("off")
plt.tight_layout(); plt.show()
'''),
    md("Generate night dataset (images + copied YOLO labels)"),
    code('''
def make_night_split(split: str, copies: int) -> int:
    src_img, src_lbl = DAY_DATASET / "images" / split, DAY_DATASET / "labels" / split
    dst_img, dst_lbl = NIGHT_DATASET / "images" / split, NIGHT_DATASET / "labels" / split
    dst_img.mkdir(parents=True, exist_ok=True); dst_lbl.mkdir(parents=True, exist_ok=True)
    jobs = [(p, c) for p in sorted(src_img.glob("*.jpg")) for c in range(copies)]

    def work(job):
        path, c = job
        stem = path.stem if copies == 1 else f"{path.stem}_n{c}"
        out = dst_img / f"{stem}.jpg"
        label = src_lbl / f"{path.stem}.txt"
        if out.exists():
            return 0
        # ziarno zależne od pliku i kopii — wynik da się odtworzyć niezależnie od kolejności wątków
        seed = (NIGHT_SEED * 1_000_003 + zlib.crc32(path.stem.encode()) % 1_000_003) * 10 + c + (0 if split == "train" else 5)
        rng = np.random.default_rng(abs(seed))
        img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return 0
        night = simulate_night(img, int(rng.integers(0, 2**31)), random_night_params(rng))
        ok, enc = cv2.imencode(".jpg", night, [cv2.IMWRITE_JPEG_QUALITY, 95])
        enc.tofile(str(out))
        if label.exists():
            shutil.copyfile(label, dst_lbl / f"{stem}.txt")
        else:
            (dst_lbl / f"{stem}.txt").write_text("")
        return 1

    t = time.time()
    with ThreadPoolExecutor(max_workers=max(2, (os.cpu_count() or 4) - 1)) as pool:
        made = sum(pool.map(work, jobs))
    print(f"{split}: {made} nowych / {len(jobs)} ({time.time() - t:.0f} s) → {dst_img}")
    return made

make_night_split("train", NIGHT_COPIES_TRAIN)
make_night_split("val", 1)
'''),
    md("Dataset config files (YAML): train = day + night, val = day + night, plus separate day / night val for evaluation"),
    code('''
NAMES = {0: "Person", 1: "Human head"}
CONFIG_DIR = NIGHT_DATASET
import yaml

def write_yaml(name, train, val):
    path = CONFIG_DIR / name
    path.write_text(yaml.safe_dump({"train": [str(p) for p in train], "val": [str(p) for p in val], "names": NAMES},
                                   allow_unicode=True), encoding="utf-8")
    return path

day_train, day_val = DAY_DATASET / "images" / "train", DAY_DATASET / "images" / "val"
night_train, night_val = NIGHT_DATASET / "images" / "train", NIGHT_DATASET / "images" / "val"
YAML_MIX = write_yaml("day_night.yaml", [day_train, night_train], [day_val, night_val])
YAML_DAY = write_yaml("val_day.yaml", [day_train], [day_val])
YAML_NIGHT = write_yaml("val_night.yaml", [night_train], [night_val])
print(YAML_MIX.read_text(encoding="utf-8"))
'''),
    md("Baseline: base model on day and night validation (before fine-tuning)"),
    code('''
HEAD = 1

def evaluate(weights, tag):
    model = YOLO(str(weights))
    rows = []
    for cond, data in (("dzień", YAML_DAY), ("noc", YAML_NIGHT)):
        m = model.val(data=str(data), imgsz=IMG_SIZE, batch=BATCH, device=0, half=True, plots=False, verbose=False,
                      project=str(RUNS_DIR), name=f"val_{tag}_{cond}", exist_ok=True)
        p, r, ap50, ap = m.box.class_result(HEAD)
        rows.append({"model": tag, "warunki": cond, "mAP50": m.box.map50, "mAP50-95": m.box.map,
                     "głowa P": p, "głowa R": r, "głowa AP50": ap50})
    return rows

baseline = evaluate(BASE_MODEL, "@@NAME@@ (bazowy)")
display(pd.DataFrame(baseline).round(4))
'''),
    md("Model fine-tuning"),
    code('''
#skip / resume: model already exported -> skip; interrupted run (last.pt) -> resume; otherwise train from BASE_MODEL
EXPORTED = PROJECT_ROOT / "models" / "YOLO" / MODEL_NAME / "weights" / "best.pt"
LAST = RUNS_DIR / MODEL_NAME / "weights" / "last.pt"
if EXPORTED.exists():
    print("Model już dotrenowany, pomijam trening:", EXPORTED)
elif LAST.exists():
    print("Wznawiam przerwany trening od", LAST)
    try:
        YOLO(str(LAST)).train(resume=True)
    except AssertionError as e:          # trening był już skończony (np. early stopping), brak czego wznawiać
        print("Nie ma czego wznawiać:", e)
else:
    #initialize model from the best day/night model
    model = YOLO(str(BASE_MODEL))

    #start fine-tuning process
    results = model.train(
        data=str(YAML_MIX),
        epochs=EPOCHS,             # Number of fine-tuning epochs
        imgsz=IMG_SIZE,            # Input image resolution (same as base model)
        batch=BATCH,               # Adjust this based on VRAM
        device=0,                  # Target GPU
        half=True,                 # FP16 precision
        workers=WORKERS,           # Number of CPU workers for data loading
        project=str(RUNS_DIR),
        name=MODEL_NAME,           # Result folder name inside 'runs/detect/'
        patience=PATIENCE,         # Early stopping patience
        exist_ok=True,             # Overwrite existing folder with the same name
        #FINE-TUNING
        optimizer="AdamW",
        lr0=LR0,                   # small initial learning rate
        lrf=LRF,                   # final LR = lr0 * lrf
        cos_lr=True,
        warmup_epochs=1,
        freeze=FREEZE or None,     # freeze first N layers (None = train everything)
        close_mosaic=5,
        #DATA AUGMENTATION (night look comes from the night dataset; colour jitter stays mild)
        degrees=10.0,              # Random rotation degrees
        flipud=0.0,                # Probability of vertical flip
        fliplr=0.5,                # Probability of horizontal flip
        hsv_h=0.0,                 # no hue shift — IR images have no colour
        hsv_s=0.3,
        hsv_v=0.5,                 # brightness jitter on top of the simulated night
        translate=0.1,             # Random translation
    )

print("Fine-tuning session finished!")
'''),
    md("Evaluation and Performance Metrics"),
    code('''
results_dir = RUNS_DIR / MODEL_NAME
results_csv = results_dir / "results.csv"
results_png = results_dir / "results.png"
print(f"Looking for results in: {results_dir}")

#display training curves (Loss, mAP, Precision, Recall)
if results_png.exists():
    img = cv2.cvtColor(cv2.imread(str(results_png)), cv2.COLOR_BGR2RGB)
    plt.figure(figsize=(20, 12)); plt.imshow(img); plt.axis("off")
    plt.title("Fine-tuning Metrics and Performance Curves", fontsize=20); plt.show()
else:
    print("Optimization in progress or results.png not found yet.")

#print final summary from the CSV log
if results_csv.exists():
    df = pd.read_csv(results_csv)
    df.columns = df.columns.str.strip()
    final_stats = df.iloc[-1]
    print("-" * 30)
    print("FINAL FINE-TUNING SUMMARY:")
    print(f"Epochs completed: {len(df)}")
    print(f"Final Box Loss:  {final_stats.get('train/box_loss', float('nan')):.4f}")
    print(f"Final Class Loss: {final_stats.get('train/cls_loss', float('nan')):.4f}")
    print(f"mAP50:           {final_stats.get('metrics/mAP50(B)', float('nan')):.4f}")
    print(f"mAP50-95:        {final_stats.get('metrics/mAP50-95(B)', float('nan')):.4f}")
    print("-" * 30)
'''),
    md("Base vs fine-tuned: day and night validation (Open Images)"),
    code('''
FT_MODEL = results_dir / "weights" / "best.pt"
tuned = evaluate(FT_MODEL, "@@NAME@@-night")
cmp = pd.DataFrame(baseline + tuned)
cmp.to_csv(results_dir / "porownanie_walidacja.csv", index=False, encoding="utf-8")
display(cmp.round(4))

pivot = cmp.pivot(index="warunki", columns="model", values="głowa R")
ax = pivot.plot.bar(figsize=(8, 4), rot=0, color=["#2a78d6", "#eb6834"])
ax.set_ylabel("recall głowy"); ax.set_title("Recall głowy: bazowy vs po fine-tuningu"); ax.set_ylim(0, 1)
plt.show()
'''),
    md("""
ChokePoint: head detection day / night (benchmark protocol)

To samo kryterium co w benchmarku komponentów: głowa wykryta, gdy ramka „head” zawiera środek oczu z ground truth.
Noc = `DEFAULT_NIGHT` z benchmarku. ChokePoint nie był używany w treningu.
Pełne porównanie: dopisz `"@@NAME@@-night"` do `YOLO` w `Benchmark_ChokePoint/NB03_Statystyki_komponentow.ipynb`.
"""),
    code('''
import bench_config as cfg
import component_benchmark as cb
from chokepoint import discover
from ai.yolo_detector import YoloDetector

CHOKEPOINT_SCENARIOS = ["p1", "p2"]
# dodatkowe modele do porównania na ChokePoint, np. wcześniej dotrenowane modele nocne
COMPARE_WITH = [(p.parents[1].name.split("_")[0], p) for p in sorted((PROJECT_ROOT / "models" / "YOLO").glob("*-night_*/weights/best.pt"))
                if p.parents[1].name.split("_")[0] != "@@NAME@@-night"]
print("Porównanie także z:", [n for n, _ in COMPARE_WITH] or "—")
sequences, _ = discover(cfg.DATASET_DIR)
rows = []
for key in CHOKEPOINT_SCENARIOS:
    data = cb.collect_items(sequences, cfg.SCENARIOS[key], 4, cfg.BASE_SEED)
    if not data:
        print(f"{key}: brak danych ChokePoint — pomijam")
        continue
    for tag, weights in [("@@NAME@@ (bazowy)", BASE_MODEL), ("@@NAME@@-night", FT_MODEL)] + COMPARE_WITH:
        det = YoloDetector(str(weights), confidence=cfg.YOLO_CONFIDENCE)
        det.load()
        for cond in ("day", "night"):
            hits = readable = 0
            for p in data["probes"]:
                img = cb.load(sequences, p["sequence"], p["frame"], cond)
                _, heads = det.detect(img)
                h = cb.head_for(heads, p["gt"].eye_center)
                if h is not None:
                    hits += 1
                    x1, y1, x2, y2 = h.box
                    readable += int(min(x2 - x1, y2 - y1) >= cfg.MIN_FACE_SIZE)
            rows.append({"scenariusz": key, "model": tag, "warunki": cond, "recall głowy": hits / len(data["probes"]),
                         "czytelne (≥ min px)": readable / len(data["probes"]), "próbek": len(data["probes"])})
        del det
chokepoint_cmp = pd.DataFrame(rows)
chokepoint_cmp.to_csv(results_dir / "porownanie_chokepoint.csv", index=False, encoding="utf-8")
display(chokepoint_cmp.round(3))
'''),
    md("Benchmark"),
    code('''
# load the model
model = YOLO(str(FT_MODEL))

# Warm-up (Important for GPU)
dummy_input = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
for _ in range(10):
    _ = model.predict(dummy_input, verbose=False)

# benchmark loop
num_frames = 100
start_time = time.time()
for _ in range(num_frames):
    results = model.predict(dummy_input, verbose=False, device=0)
total_time = time.time() - start_time

print("-" * 30)
print(f"PERFORMANCE REPORT ({MODEL_NAME})")
print(f"Average Inference Time: {total_time / num_frames * 1000:.2f} ms")
print(f"Throughput:             {num_frames / total_time:.2f} FPS")
print(f"Device:                {torch.cuda.get_device_name(0)}")
print("-" * 30)
'''),
    md("""
Export to models/YOLO (visible in Guardian.Desktop → Ustawienia → „Model nocny”)

Folder ma ten sam układ co pozostałe modele (`args.yaml`, `results.csv`, `weights/best.pt`).
`SET_AS_NIGHT_MODEL = True` dodatkowo ustawia go jako model nocny stacji (`Guardian.Desktop/data/app_settings.json`,
pole `night_yolo_model`); aplikację trzeba wtedy uruchomić ponownie. Model nocny działa tylko na klatkach IR / bardzo
ciemnych, więc gorszy wynik w dzień nie ma znaczenia — liczy się tabela ChokePoint dla nocy powyżej.
Poprzedni model nocny można przywrócić w Ustawieniach (pole „Model nocny”).
"""),
    code('''
SET_AS_NIGHT_MODEL = @@SET_NIGHT@@

target = PROJECT_ROOT / "models" / "YOLO" / MODEL_NAME
(target / "weights").mkdir(parents=True, exist_ok=True)
for name in ("args.yaml", "results.csv", "porownanie_walidacja.csv", "porownanie_chokepoint.csv"):
    if (results_dir / name).exists():
        shutil.copyfile(results_dir / name, target / name)
for name in ("best.pt", "last.pt"):
    if (results_dir / "weights" / name).exists():
        shutil.copyfile(results_dir / "weights" / name, target / "weights" / name)
print("Skopiowano do:", target)

if SET_AS_NIGHT_MODEL:
    settings_path = PROJECT_ROOT / "Guardian.Desktop" / "data" / "app_settings.json"
    current = json.loads(settings_path.read_text(encoding="utf-8")) if settings_path.exists() else {}
    current["night_yolo_model"] = MODEL_NAME
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Model nocny stacji:", MODEL_NAME, "→", settings_path)
'''),
    code('''
#zwolnienie pamięci karty przed kolejną częścią (cała pamięć wraca dopiero po zamknięciu kernela)
import gc
for _name in ("model", "results", "det"):
    globals().pop(_name, None)
gc.collect()
torch.cuda.empty_cache()
'''),
]


# Wersja 2: modele bazowe z YOLO_Training_V2.ipynb (zbiór bez zdjęć wspólnych train/val).
# Nazwy folderów jak w run_name() w YOLO_Training_V2 (S10000, E150). Wyniki ChokePoint (recall) są jeszcze z V1.
V2 = dict(version=2, day_ds="Person&Head_DataSet_V2_train12k", night_ds="Person&Head_Night_V2_train12k", day_nb="YOLO_Training_V2",
          runs={"yolo26m": "yolo26m_V2_S12000_E150_IMG800", "yolov8m": "yolov8m_V2_S12000_E150_IMG800",
                "yolo26s": "yolo26s_V2_S12000_E150_IMG640", "yolov8n": "yolov8n_V2_S12000_E100_IMG640"},
          batch={}, set_night=False, r_note=" (modele V1; po treningu V2 trzeba powtórzyć benchmark)")
V1 = dict(version=1, day_ds="Person&Head_DataSet", night_ds="Person&Head_Night", day_nb="YOLO_Training_Blackwell",
          runs={}, batch={}, set_night=None, r_note="")


def render(name: str, ver: dict = V1) -> list:
    p = dict(PROFILES[name])
    p["run"] = ver["runs"].get(name, p["run"])
    p["batch"] = ver["batch"].get(name, p["batch"])
    r = p["recall"]
    tokens = {"@@DAY_DS@@": ver["day_ds"], "@@NIGHT_DS@@": ver["night_ds"], "@@DAY_NB@@": ver["day_nb"],
              "@@VERSION@@": str(ver["version"]), "@@R_NOTE@@": ver["r_note"], "@@NAME@@": name, "@@RUN@@": p["run"], "@@WHY@@": p["why"], "@@IMG@@": str(p["img"]),
              "@@BATCH@@": str(p["batch"]), "@@SET_NIGHT@@": str(p.get("set_night", False) if ver["set_night"] is None else ver["set_night"]), "@@R_DAY@@": f"{r[0]:g}% (P1) / {r[1]:g}% (P2)",
              "@@R_NIGHT@@": f"{r[2]:g}% / {r[3]:g}%"}
    cells = []
    for cell in CELLS:
        text = cell.source
        for k, v in tokens.items():
            text = text.replace(k, v)
        assert "@@" not in text, text[:80]
        cells.append(md(text) if cell.cell_type == "markdown" else code(text))
    return cells


def render_many(names: list[str], ver: dict = V1) -> list:
    """Kilka modeli w jednym notatniku, jeden po drugim (np. trening na noc). Każda część definiuje swoje zmienne."""
    cells = [md(f"# Fine-tuning YOLO na noc: {', '.join(names)} (jeden po drugim)\n\n"
                "Każda część poniżej to pełny notatnik dla jednego modelu. Nocne dane są wspólne "
                f"(`datasets/{ver['night_ds']}`, tworzone raz). Uruchom wszystko (Run All) — modele trenują się po kolei.")]
    for i, name in enumerate(names, 1):
        cells.append(md(f"---\n# Część {i}: {name}"))
        cells += render(name, ver)
    return cells


def main():
    import sys
    args = sys.argv[1:]
    if args and args[0] == "--v2":
        # python build_night_finetune.py --v2  → YOLO_Night_FineTuning_V2.ipynb (4 modele po kolei)
        names = args[1].split("+") if len(args) > 1 else list(PROFILES)
        nb = nbf.v4.new_notebook(cells=render_many(names, V2), metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.9"}})
        nbf.validate(nb)
        out = YOLO_DIR / "YOLO_Night_FineTuning_V2.ipynb"
        nbf.write(nb, out)
        print("zapisano", out)
        return
    for arg in args or list(PROFILES):
        names = arg.split("+")
        if len(names) > 1:
            nb = nbf.v4.new_notebook(cells=render_many(names), metadata={
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3.11.9"}})
            nbf.validate(nb)
            out = YOLO_DIR / f"YOLO_Night_FineTuning_{'_'.join(names)}.ipynb"
            nbf.write(nb, out)
            print("zapisano", out)
            continue
        name = names[0]
        nb = nbf.v4.new_notebook(cells=render(name), metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.9"}})
        nbf.validate(nb)
        out = YOLO_DIR / PROFILES[name]["notebook"]
        nbf.write(nb, out)
        print("zapisano", out)


if __name__ == "__main__":
    main()
