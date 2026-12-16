"""Generuje notatniki Jupyter benchmarku (NB0x_*.ipynb) z definicji komórek poniżej.

Notatniki to te same kroki co skrypty CLI (run_benchmark.py, component_benchmark.py, ...),
tylko podzielone na komórki, żeby dało się je odpalać kawałkami. Logika (pomiar, metryki,
raporty) zostaje w modułach .py i jest importowana — notatnik i CLI liczą to samo.

    python notebooks_src/build_notebooks.py      # (z folderu scripts/Benchmark_ChokePoint) nadpisuje NB*.ipynb
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

OUT_DIR = Path(__file__).resolve().parents[1]


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip("\n"))


def code(text: str):
    return nbf.v4.new_code_cell(text.strip("\n"))


SETUP = '''
# Wspólny start: ścieżki, zmienne środowiska TensorFlow, konfiguracja benchmarku.
import os, sys, json, time, platform
from pathlib import Path
from datetime import datetime

os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")   # TF (DeepFace) nie zajmuje całej karty potrzebnej YOLO
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

BENCH_DIR = Path.cwd()
assert (BENCH_DIR / "bench_config.py").exists(), "Otwórz notatnik z folderu scripts/Benchmark_ChokePoint"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

# "cpu" ukrywa kartę graficzną (pomiar szybkości bez GPU). Ustaw PRZED załadowaniem modeli;
# po zmianie zrestartuj kernel.
DEVICE = "auto"

import numpy as np
import pandas as pd
import bench_config as cfg          # dodaje Guardian.Desktop do sys.path, czyta progi z aplikacji
cfg.apply_device(DEVICE)

from IPython.display import Image, Markdown, display
pd.set_option("display.max_columns", 60, "display.width", 250)
print("Folder benchmarku:", BENCH_DIR)
print("Zbiór ChokePoint: ", cfg.DATASET_DIR, "(jest)" if cfg.DATASET_DIR.exists() else "(BRAK)")
print("Domyślny model aplikacji:", cfg.APP_YOLO, "+", cfg.DEFAULT_FACE_MODEL)
'''

SHOW_HELPERS = '''
def show_md(path: Path, max_chars: int = 20000):
    """Wyświetla raport Markdown (obrazki z charts/ są pokazywane osobno — show_charts)."""
    text = Path(path).read_text(encoding="utf-8")
    display(Markdown(text[:max_chars]))

def show_charts(folder: Path, pattern: str = "*.png", width: int = 900):
    for png in sorted(Path(folder).glob(pattern)):
        print(png.name)
        display(Image(filename=str(png), width=width))
'''


# ==========================================================================================
# NB01 — kontrola danych + podgląd nocy + szacowanie czasu (check_dataset.py, estimate.py)
# ==========================================================================================
def nb01():
    return [
        md("""
# 01 · Kontrola danych i szacowanie czasu

Odpowiednik `check_dataset.py --preview` i `estimate.py`. Kolejność:
1. czy ChokePoint jest rozpakowany i ile danych trafi do każdego scenariusza,
2. podgląd klatki dzień | noc (symulacja z `night.py`),
3. pomiar czasu modeli na próbce klatek i szacunek, ile potrwają pozostałe notatniki.
"""),
        code(SETUP),
        md("## 1. Sekwencje i ground truth"),
        code('''
from collections import Counter
from chokepoint import build_passes, discover, read_image
from night import DEFAULT_NIGHT, simulate_night
from runner import scenario_sequences, make_plan

sequences, warnings = discover(cfg.DATASET_DIR)
print(f"Sekwencje z klatkami i ground truth: {len(sequences)}")
rows = []
for name, s in sorted(sequences.items()):
    persons = {f.person_id for faces in s.gt.values() for f in faces}
    rows.append({"sekwencja": name, "klatek": len(s.frame_files), "z twarzą": len(s.gt), "osób": len(persons),
                 "przejść": len(build_passes(s, cfg.PASS_GAP_FRAMES)), "pustych": len(s.background_frames)})
display(pd.DataFrame(rows))
for w in warnings:
    print("UWAGA:", w)
'''),
        md("## 2. Gotowość scenariuszy (p1, p2)"),
        code('''
ready = {}
for key, sc in cfg.SCENARIOS.items():
    enroll_s = scenario_sequences(sequences, sc, "enroll")
    probe_s = scenario_sequences(sequences, sc, "probe")
    enroll = {f.person_id for s in enroll_s for faces in s.gt.values() for f in faces}
    probe = {f.person_id for s in probe_s for faces in s.gt.values() for f in faces}
    frames = sum(len(p.frames[::cfg.FRAME_STEP]) for s in probe_s for p in build_passes(s, cfg.PASS_GAP_FRAMES))
    ready[key] = bool(enroll_s and probe_s and len(enroll & probe) >= 4)
    print(f"[{key}] {sc.label}: {'GOTOWY' if ready[key] else 'BRAK DANYCH'}")
    print(f"   rejestracja: {len(enroll_s)} sekw., testy: {len(probe_s)} sekw.; osoby wspólne: {len(enroll & probe)}; "
          f"klatek testowych przy {cfg.FPS_DATASET / cfg.FRAME_STEP:g} kl./s: {frames}")
print("\\nWYNIK:", "OK — można uruchamiać benchmark" if any(ready.values()) else "PROBLEM — sprawdź uwagi powyżej")
'''),
        md("## 3. Podgląd: dzień | noc (zielone kropki = oczy z ground truth)"),
        code('''
import cv2
import matplotlib.pyplot as plt
%matplotlib inline

PREVIEW_SEQUENCE = None      # np. "P1E_S2_C1"; None = pierwsza sekwencja
s = sequences[PREVIEW_SEQUENCE or sorted(sequences)[0]]
n = sorted(s.gt)[len(s.gt) // 2]
day = read_image(s.frame_files[n])
night = simulate_night(day, seed=0, params=DEFAULT_NIGHT)
marked = day.copy()
for f in s.gt[n]:
    for eye in (f.left_eye, f.right_eye):
        if eye:
            cv2.circle(marked, (int(eye[0]), int(eye[1])), 4, (0, 255, 0), -1)
plt.figure(figsize=(16, 6))
plt.imshow(cv2.cvtColor(np.hstack([marked, night]), cv2.COLOR_BGR2RGB)); plt.axis("off")
plt.title(f"{s.name}, klatka {n}: dzień | noc ({DEFAULT_NIGHT})", fontsize=9)
plt.show()
'''),
        md("""
## 4. Szacowanie czasu — konfiguracja

Mierzy każdy model na `SAMPLE` klatkach. Przy pierwszym uruchomieniu DeepFace pobiera wagi modeli.
"""),
        code('''
SAMPLE = 30                                  # liczba klatek do pomiaru
REPEATS = cfg.REPEATS
YOLO = list(cfg.PRESELECTED_YOLO)            # ["all"] = wszystkie modele
CAMERAS = [1, 2, 4, 8]

from ai.augmentation import AUGMENTATIONS
from ai.face_embedder import FaceEmbedder
from ai.types import crop_box
from ai.yolo_detector import YoloDetector

yolo_all = cfg.available_yolo_models()
if YOLO != ["all"]:
    yolo_all = {k: v for k, v in yolo_all.items() if k in YOLO} or yolo_all
app_faces = list(cfg.APP_FACE_MODELS)
all_faces = app_faces + list(cfg.EXTRA_FACE_MODELS)

rng = np.random.default_rng(0)
pool = [(s, n) for s in sequences.values() for n in s.gt]
sample = [pool[i] for i in rng.choice(len(pool), min(SAMPLE, len(pool)), replace=False)]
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
'''),
        md("## 5. Czas YOLO"),
        code('''
yolo_stats, crops = {}, []
for name, path in yolo_all.items():
    t = time.perf_counter()
    det = YoloDetector(str(path), confidence=cfg.YOLO_CONFIDENCE)
    det.load()
    load_s = time.perf_counter() - t
    readable_per_frame = []
    t = time.perf_counter()
    for img in images:
        _, heads = det.detect(img)
        readable = 0
        for h in heads[: cfg.MAX_FACES_PER_FRAME]:
            c = crop_box(img, h.box, cfg.FACE_CROP_MARGIN)
            if c.size and min(c.shape[:2]) >= cfg.MIN_FACE_SIZE:
                readable += 1
                if len(crops) < SAMPLE:
                    crops.append(c.copy())
        readable_per_frame.append(readable)
    ms = (time.perf_counter() - t) * 1000 / len(images)
    yolo_stats[name] = {"ms": ms, "load_s": load_s, "faces_per_frame": float(np.mean(readable_per_frame))}
    del det
if not crops:
    crops = [img[100:260, 300:440] for img in images[:10]]
display(pd.DataFrame(yolo_stats).T.round(2))
'''),
        md("## 6. Czas modeli twarzy (DeepFace)"),
        code('''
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
        face_stats[name] = {"ms": (time.perf_counter() - t) * 1000 / len(crops), "load_s": load_s}
    except Exception as exc:  # noqa: BLE001
        print(f"{name}: BŁĄD {exc}")
display(pd.DataFrame(face_stats).T.round(1))
'''),
        md("## 7. Szacunek czasu benchmarku jakości i testu obciążenia"),
        code('''
from estimate import fmt_h

def scenario_seconds(scenario, faces, yolos=None):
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
        per_run = y["load_s"] + enroll_frames * (read_ms + y["ms"]) / 1000 + enroll_embeds * embed_ms / 1000
        for cond_extra in (0.0, night_ms):               # dzień, noc
            per_run += (n_frames + n_bg) * (read_ms + cond_extra + y["ms"]) / 1000
            per_run += n_frames * y["faces_per_frame"] * embed_ms / 1000
        total += per_run
    return total * REPEATS, {"frames": n_frames, "background": n_bg}

pre = [y for y in cfg.PRESELECTED_YOLO if y in yolo_stats]
rows, result = [], {"read_ms": read_ms, "night_ms": night_ms, "yolo": yolo_stats, "faces": face_stats, "scenarios": {}}
for key, sc in cfg.SCENARIOS.items():
    if not ready.get(key):
        continue
    s_app, info = scenario_seconds(sc, app_faces)
    s_all, _ = scenario_seconds(sc, all_faces)
    s_pre, _ = scenario_seconds(sc, all_faces, pre)
    result["scenarios"][key] = {"seconds_app_faces": s_app, "seconds_all_faces": s_all,
                                "seconds_preselected_all_faces": s_pre, **info}
    rows.append({"scenariusz": sc.label, "klatek": info["frames"], "modele twarzy z aplikacji": fmt_h(s_app),
                 "+ 4 dodatkowe": fmt_h(s_all), "preselekcja YOLO, 6 twarzy": fmt_h(s_pre)})
display(pd.DataFrame(rows))

probe = scenario_sequences(sequences, cfg.SCENARIOS[cfg.DEFAULT_SCENARIO], "probe")
if probe:
    play = np.mean([len(s.frame_files) for s in probe]) / cfg.FPS_DATASET + 3
    load_total = play * len(CAMERAS) * 2 * REPEATS
    print(f"Test obciążenia ({CAMERAS} kamer, dzień + noc, {REPEATS} przebiegi): {fmt_h(load_total)}")
    result["load_test_seconds"] = load_total
out = cfg.RESULTS_DIR / ("estimate_cpu.json" if DEVICE == "cpu" else "estimate.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
print("Zapisano:", out)
'''),
    ]


# ==========================================================================================
# NB02 — benchmark jakości całego pipeline'u (run_benchmark.py)
# ==========================================================================================
def nb02():
    return [
        md("""
# 02 · Benchmark jakości pipeline'u (YOLO × model twarzy, dzień i noc)

Odpowiednik `run_benchmark.py`. Każda kombinacja YOLO × model twarzy przechodzi przez klasy Guardian.Desktop
(`YoloDetector`, `FaceEmbedder`, `FaceMatcher`, `MonitoringPipeline._recognize_faces`, `IncidentEventTracker`).

**Praca kawałkami.** Wyniki każdej pary (przebieg, YOLO) są zapisywane od razu w `results/<folder>/<scenariusz>/raw`
z plikiem `.done`. Komórki można przerwać i uruchomić później — policzone części są pomijane.
Żeby wrócić do przerwanego benchmarku po restarcie kernela, ustaw `RESUME_DIR` w konfiguracji.
"""),
        code(SETUP),
        code(SHOW_HELPERS),
        md("## 1. Konfiguracja"),
        code('''
SCENARIOS = ["p1", "p2"]                   # p1 = portal 1 (wnętrze), p2 = portal 2 (zmienne światło)
YOLO = list(cfg.PRESELECTED_YOLO)          # ["all"] = wszystkie; domyślnie 4 bazowe + 4 nocne (-night)
FACE_MODELS = list(cfg.APP_FACE_MODELS)    # model aplikacji (SFace)
EXTRA_FACE_MODELS = False                  # True = + Facenet512, Facenet, ArcFace, VGG-Face, GhostFaceNet
CONDITIONS = ["day", "night"]
REPEATS = cfg.REPEATS                      # 3 losowania domowników
FRAME_STEP = cfg.FRAME_STEP                # co która klatka nagrania 30 kl./s (3 = 10 kl./s jak w aplikacji)
HOUSEHOLD = cfg.HOUSEHOLD_SIZE
MAX_PASSES = None                          # limit przejść na sekwencję (szybki test), None = wszystkie
AUGMENTATION = cfg.USE_AUGMENTATION
QUICK = False                              # test działania: 2 YOLO, 1 przebieg, 4 przejścia na sekwencję
OUT_NAME = None                            # nazwa folderu w results/ (None = data_godzina)
RESUME_DIR = None                          # np. cfg.RESULTS_DIR / "2026-11-14_2100" — dokończ istniejący

yolo_all = cfg.available_yolo_models()
print("Dostępne YOLO:", ", ".join(yolo_all))
print("Modele twarzy (aplikacja):", ", ".join(cfg.APP_FACE_MODELS), "· dodatkowe:", ", ".join(cfg.EXTRA_FACE_MODELS))
'''),
        md("## 2. Dane"),
        code('''
from chokepoint import discover
from runner import BenchmarkRunner, make_plan, scenario_sequences
from report import build_report, build_scenario_comparison
from run_benchmark import hardware_info
%matplotlib inline

sequences, warnings = discover(cfg.DATASET_DIR)
for w in warnings:
    print("uwaga:", w)
assert sequences, "Nie znaleziono sekwencji z ground truth — uruchom NB01_Dane_i_szacowanie"
print(f"Sekwencji: {len(sequences)}")
'''),
        md("## 3. Folder wyników i parametry scenariuszy (`meta.json`)"),
        code('''
if RESUME_DIR is not None:
    out_dir = Path(RESUME_DIR)
    top = json.loads((out_dir / "benchmark.json").read_text(encoding="utf-8"))
    scenario_keys = top["scenarios"]
else:
    if QUICK:
        REPEATS, MAX_PASSES = 1, MAX_PASSES or 4
        YOLO = [m for m in cfg.QUICK_YOLO if m in yolo_all]
    scenario_keys = [k for k in SCENARIOS
                     if scenario_sequences(sequences, cfg.SCENARIOS[k], "enroll") and scenario_sequences(sequences, cfg.SCENARIOS[k], "probe")]
    name = OUT_NAME or datetime.now().strftime("%Y-%m-%d_%H%M") + ("_quick" if QUICK else "") + ("_cpu" if DEVICE == "cpu" else "")
    out_dir = cfg.RESULTS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = {"yolo": YOLO, "face_models": FACE_MODELS, "extra_face_models": EXTRA_FACE_MODELS, "conditions": CONDITIONS,
             "repeats": REPEATS, "frame_step": FRAME_STEP, "household": HOUSEHOLD, "max_passes": MAX_PASSES,
             "no_augmentation": not AUGMENTATION, "device": DEVICE}
    (out_dir / "benchmark.json").write_text(json.dumps({"scenarios": scenario_keys, "args": saved}, indent=2), encoding="utf-8")

metas = {}
for key in scenario_keys:
    scenario = cfg.SCENARIOS[key]
    sc_dir = out_dir / key
    meta_path = sc_dir / "meta.json"
    if meta_path.exists():
        metas[key] = json.loads(meta_path.read_text(encoding="utf-8"))
        continue
    names = list(yolo_all) if YOLO == ["all"] else [y for y in YOLO if y in yolo_all]
    missing = [y for y in YOLO if y != "all" and y not in yolo_all]
    assert not missing, f"Nieznane modele YOLO: {missing}"
    faces = list(FACE_MODELS) + ([m for m in cfg.EXTRA_FACE_MODELS if m not in FACE_MODELS] if EXTRA_FACE_MODELS else [])
    used = scenario_sequences(sequences, scenario, "enroll") + scenario_sequences(sequences, scenario, "probe")
    sc_dir.mkdir(parents=True, exist_ok=True)
    import night
    meta = {"scenario": key, "scenario_label": scenario.label, "started": datetime.now().isoformat(timespec="seconds"),
            "dataset": str(cfg.DATASET_DIR), "sequences": [s.name for s in used], "yolo_models": names, "face_models": faces,
            "conditions": CONDITIONS, "repeats": REPEATS, "seeds": [cfg.BASE_SEED + r for r in range(1, REPEATS + 1)],
            "frame_step": FRAME_STEP, "household": HOUSEHOLD, "max_passes": MAX_PASSES, "augmentation": AUGMENTATION,
            "sensitivity": cfg.SENSITIVITY_LEVEL, "yolo_confidence": cfg.YOLO_CONFIDENCE,
            "face_thresholds": {m: cfg.face_threshold(m) for m in faces},
            "enroll_sessions": scenario.enroll_sessions, "probe_sessions": scenario.probe_sessions,
            "night_params": night.DEFAULT_NIGHT.as_dict()}
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    metas[key] = meta

print("Wyniki:", out_dir)
for key, meta in metas.items():
    print(f"  {key}: YOLO {meta['yolo_models']} × {meta['face_models']} · {meta['conditions']} · {meta['repeats']} przebiegi"
          + (" · GOTOWE" if meta.get("finished") else ""))
'''),
        md("""
## 4. Funkcja uruchamiająca jeden kawałek

`run_part(scenariusz, przebieg, yolo=None)` liczy jeden przebieg (losowanie domowników) dla wybranych modeli YOLO
(None = wszystkie z `meta.json`). Modele twarzy są ładowane raz na scenariusz i trzymane w pamięci.
"""),
        code('''
_runners, _t_started = {}, {}

def get_runner(key, yolo_names):
    meta = metas[key]
    models = {n: yolo_all[n] for n in yolo_names}
    runner = _runners.get(key)
    if runner is None:
        runner = BenchmarkRunner(sequences, models, meta["face_models"], out_dir / key,
                                 conditions=meta["conditions"], use_augmentation=meta["augmentation"])
        _runners[key] = runner
    runner.yolo_models = models
    return runner

def run_part(key, run, yolo=None):
    meta = metas[key]
    yolo_names = [yolo] if isinstance(yolo, str) else (yolo or meta["yolo_models"])
    _t_started.setdefault(key, time.perf_counter())
    seed = cfg.BASE_SEED + run
    plan = make_plan(sequences, run, seed, meta["frame_step"], meta["household"], meta.get("max_passes"), cfg.SCENARIOS[key])
    frames = sum(len(f) for _, f in plan.probe_passes)
    print(f"=== {key} · przebieg {run}/{meta['repeats']} (ziarno {seed}) · YOLO {yolo_names}: "
          f"{len(plan.probe_passes)} przejść, {frames} klatek, domownicy: {', '.join(plan.household)}")
    get_runner(key, yolo_names).run(plan, resume=True)

def status():
    rows = []
    for key, meta in metas.items():
        raw = out_dir / key / "raw"
        for run in range(1, meta["repeats"] + 1):
            for y in meta["yolo_models"]:
                done = (raw / f"run{run}_{y.replace('/', '-')}.done").exists()
                rows.append({"scenariusz": key, "przebieg": run, "yolo": y, "gotowe": "✔" if done else ""})
    return pd.DataFrame(rows).pivot_table(index=["scenariusz", "przebieg"], columns="yolo", values="gotowe", aggfunc="first")

status()
'''),
        md("## 5a. Kawałek: jeden scenariusz, jeden przebieg (przykład — zmień według potrzeb)"),
        code('''
run_part("p1", 1)                       # albo run_part("p1", 1, yolo="yolov8n")
status()
'''),
        md("## 5b. Wszystko, co zostało (pomija policzone części)"),
        code('''
for key, meta in metas.items():
    if meta.get("finished"):
        continue
    for run in range(1, meta["repeats"] + 1):
        run_part(key, run)
status()
'''),
        md("## 6. Raporty scenariuszy i porównanie (można uruchomić też na niepełnych wynikach)"),
        code('''
for key, meta in metas.items():
    sc_dir = out_dir / key
    if not list((sc_dir / "raw").glob("*.done")):
        print(f"{key}: brak policzonych danych — pomijam")
        continue
    all_done = all((sc_dir / "raw" / f"run{r}_{y.replace('/', '-')}.done").exists()
                   for r in range(1, meta["repeats"] + 1) for y in meta["yolo_models"])
    if all_done and not meta.get("finished"):
        meta["finished"] = datetime.now().isoformat(timespec="seconds")
        if key in _t_started:
            meta["duration_min"] = round((time.perf_counter() - _t_started[key]) / 60, 1)
        meta["hardware"] = hardware_info()
        (sc_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Raport {key}:", build_report(sc_dir, meta), "" if all_done else "(NIEPEŁNE dane)")
if len(metas) > 1:
    print("Porównanie scenariuszy:", build_scenario_comparison(out_dir))
'''),
        md("## 7. Ranking (dzień / noc) — główne kryterium: F1 alarmów"),
        code('''
COLS = ["yolo", "face_model", "event_f1_mean", "event_f1_std", "tar_end_to_end_mean", "household_false_alarm_rate_mean",
        "stranger_detection_rate_mean", "pipeline_fps_mean"]
for key in metas:
    for cond in ("day", "night"):
        path = out_dir / key / "tables" / f"ranking_{cond}.csv"
        if path.exists():
            df = pd.read_csv(path)
            print(f"\\n{key} · {cond}")
            display(df[[c for c in COLS if c in df.columns]].round(3))
'''),
        md("## 8. Wykresy"),
        code('''
for key in metas:
    show_charts(out_dir / key / "charts")
'''),
    ]


# ==========================================================================================
# NB03 — statystyki komponentów (component_benchmark.py)
# ==========================================================================================
def nb03():
    return [
        md("""
# 03 · Statystyki komponentów: sam model twarzy, samo YOLO, wpływ wycięcia

Odpowiednik `component_benchmark.py`. Trzy poziomy, każdy w osobnej komórce:
1. **sam model twarzy** — wycinek wzorcowy z ground truth (oczy), bez YOLO,
2. **samo YOLO** — precyzja / recall / F1 głowy, fałszywe detekcje, jakość ramki, czas,
3. **wpływ wycięcia** — stały model twarzy na wycinkach z każdego YOLO vs wycinek wzorcowy.

Poziomy 2 i 3 liczą się razem (te same detekcje), poziom 1 jest niezależny.
"""),
        code(SETUP),
        code(SHOW_HELPERS),
        md("## 1. Konfiguracja"),
        code('''
SCENARIOS = ["p1", "p2"]
YOLO = list(cfg.PRESELECTED_YOLO)          # ["all"] = wszystkie; domyślnie 4 bazowe + 4 nocne (-night)
FACE_MODELS = list(cfg.APP_FACE_MODELS)
EXTRA_FACE_MODELS = True                   # + ArcFace, SFace, VGG-Face, GhostFaceNet
REF_FACE_MODEL = cfg.DEFAULT_FACE_MODEL     # model twarzy do poziomu 3
CONDITIONS = ["day", "night"]
REPEATS = cfg.REPEATS
FRAMES_PER_PASS = 4
CALIBRATE = True                           # geometria ramki wzorcowej z domyślnego YOLO aplikacji
OUT_DIR = None                             # None = results/komponenty_<data>; podaj istniejący, żeby dopisać

from chokepoint import discover
import component_benchmark as cb
%matplotlib inline

face_models = list(dict.fromkeys(FACE_MODELS + (list(cfg.EXTRA_FACE_MODELS) if EXTRA_FACE_MODELS else [])))
yolo_all = cfg.available_yolo_models()
missing = [k for k in YOLO if k != "all" and k not in yolo_all]
assert not missing, f"Nieznane modele YOLO: {missing}"
yolo = yolo_all if YOLO == ["all"] else {k: yolo_all[k] for k in YOLO}
root = Path(OUT_DIR) if OUT_DIR else cfg.RESULTS_DIR / ("komponenty_" + datetime.now().strftime("%Y-%m-%d_%H%M"))
sequences, _ = discover(cfg.DATASET_DIR)
print("Wyniki:", root, "· YOLO:", list(yolo), "· twarze:", face_models)
'''),
        md("## 2. Próbki i kalibracja ramki wzorcowej"),
        code('''
from ai.yolo_detector import YoloDetector

state = {}
for key in SCENARIOS:
    sc = cfg.SCENARIOS[key]
    data = cb.collect_items(sequences, sc, FRAMES_PER_PASS, cfg.BASE_SEED)
    if not data:
        print(f"[{key}] brak danych — pomijam")
        continue
    out = root / key
    (out / "tables").mkdir(parents=True, exist_ok=True)
    geom = dict(cb.DEFAULT_GEOMETRY, source="domyślna", n=0)
    if CALIBRATE and cfg.DEFAULT_YOLO in yolo_all:
        d = YoloDetector(str(yolo_all[cfg.DEFAULT_YOLO]), confidence=cfg.YOLO_CONFIDENCE)
        d.load()
        geom = cb.calibrate(sequences, data, d)
        del d
    meta = {"scenario": key, "scenario_label": sc.label, "geometry": geom, "n_probes": len(data["probes"]),
            "n_candidates": len(data["candidates"]), "repeats": REPEATS, "ref_face_model": REF_FACE_MODEL,
            "face_models": face_models, "yolo": list(yolo), "conditions": CONDITIONS, "frames_per_pass": FRAMES_PER_PASS,
            "training_metrics": cb.training_metrics(list(yolo)),
            "hardware": f"{platform.platform()} · {platform.processor()}", "device": "cpu" if DEVICE == "cpu" else "gpu"}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    state[key] = {"data": data, "geom": geom, "out": out}
    print(f"[{key}] {sc.label}: {len(data['probes'])} próbek, {len(data['candidates'])} kandydatów · ramka: {geom}")
'''),
        md("## 3. Poziom 1 — sam model twarzy (bez YOLO)"),
        code('''
from progress import say
for key, st in state.items():
    rows = cb.level_face(sequences, st["data"], st["geom"], face_models, CONDITIONS, REPEATS, st["out"], say)
    pd.DataFrame(rows).to_csv(st["out"] / "tables" / "face_runs.csv", index=False)
    print(f"[{key}] zapisano face_runs.csv ({len(rows)} wierszy)")
'''),
        md("## 4. Poziomy 2 i 3 — samo YOLO oraz wpływ wycięcia"),
        code('''
DO_CROP = True        # False = tylko poziom 2 (szybciej)
for key, st in state.items():
    det_rows, crop_rows = cb.level_yolo(sequences, st["data"], st["geom"], yolo, CONDITIONS, REPEATS,
                                        REF_FACE_MODEL, st["out"], say, DO_CROP)
    pd.DataFrame(det_rows).to_csv(st["out"] / "tables" / "yolo_runs.csv", index=False)
    if crop_rows:
        pd.DataFrame(crop_rows).to_csv(st["out"] / "tables" / "crop_runs.csv", index=False)
    print(f"[{key}] zapisano yolo_runs.csv" + (" i crop_runs.csv" if crop_rows else ""))
'''),
        md("## 5. Raport (tabele + wykresy K1–K3)"),
        code('''
for key, st in state.items():
    report = cb.build_component_report(st["out"])
    print(report)
    show_md(report)
    show_charts(st["out"] / "charts")
'''),
        md("## 6. Przeliczenie raportów z istniejącego folderu (bez liczenia)"),
        code('''
REPORT_ONLY = None    # np. cfg.RESULTS_DIR / "komponenty_2026-11-16_2154"
if REPORT_ONLY:
    for d in sorted(p.parent for p in Path(REPORT_ONLY).rglob("meta.json")):
        print(cb.build_component_report(d))
'''),
    ]


# ==========================================================================================
# NB04 — test obciążenia (load_test.py)
# ==========================================================================================
def nb04():
    return [
        md("""
# 04 · Test obciążenia: 1 / 2 / 4 / 8 kamer naraz

Odpowiednik `load_test.py`. Każda symulowana kamera odtwarza inną sekwencję w czasie rzeczywistym, a analiza
działa jak `CameraWorker` z aplikacji (najnowsza klatka, limit 10 kl./s, wspólny pipeline i blokada YOLO + DeepFace).

Każda kombinacja (warunki, przebieg, liczba kamer) jest zapisywana z plikiem `.done`, więc komórkę 5 można
przerwać i uruchomić ponownie. Klatki nocne są generowane raz do `cache/night/` (ok. 2 GB).
"""),
        code(SETUP),
        code(SHOW_HELPERS),
        md("## 1. Konfiguracja"),
        code('''
CAMERAS = [1, 2, 4, 8]
SCENARIO = cfg.DEFAULT_SCENARIO                 # z którego scenariusza brać nagrania kamer
YOLO = [cfg.APP_YOLO]                           # model aplikacji na całą dobę; np. ["desktop/yolo26m", "yolov8n"]
NIGHT_YOLO = "brak"                             # "brak" = jeden model w dzień i w nocy (jak aplikacja), "auto" = wersja -night, albo nazwa
FACE_MODELS = [cfg.DEFAULT_FACE_MODEL]
CONDITIONS = ["day", "night"]
REPEATS = cfg.REPEATS
MAX_FPS = cfg.ANALYSIS_MAX_FPS
DURATION = None                                 # skróć odtwarzanie do N s na kamerę (None = całe nagranie, ok. 80 s)
HOUSEHOLD = cfg.HOUSEHOLD_SIZE
RESUME_DIR = None                               # np. cfg.RESULTS_DIR / "load_2026-11-15_0538"

import threading
import load_test as lt
from chokepoint import discover
from load_report import build_load_report
from runner import embed_gallery, enroll_crops, make_plan, scenario_sequences
from ai.face_embedder import FaceEmbedder
from ai.face_matcher import FaceMatcher
from ai.motion_detector import MotionDetector
from ai.pipeline import MonitoringPipeline
from ai.yolo_detector import YoloDetector
%matplotlib inline

yolo_all = cfg.available_yolo_models()
if RESUME_DIR:
    out_dir = Path(RESUME_DIR)
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    CAMERAS, CONDITIONS, REPEATS = meta["cameras"], meta["conditions"], meta["repeats"]
    MAX_FPS, DURATION, HOUSEHOLD = meta["max_fps"], meta["duration"], meta["household"]
    SCENARIO, YOLO, FACE_MODELS = meta.get("scenario", SCENARIO), meta["yolo_models"], meta["face_models"]
    night_yolo = meta.get("night_yolo", {})      # starsze wyniki: bez modelu nocnego
else:
    night_yolo = {y: cfg.resolve_night_yolo(y, NIGHT_YOLO, yolo_all) for y in YOLO}
    out_dir = cfg.RESULTS_DIR / ("load_" + datetime.now().strftime("%Y-%m-%d_%H%M") + ("_cpu" if DEVICE == "cpu" else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"started": datetime.now().isoformat(timespec="seconds"), "cameras": CAMERAS, "conditions": CONDITIONS,
            "repeats": REPEATS, "max_fps": MAX_FPS, "duration": DURATION, "household": HOUSEHOLD, "yolo_models": YOLO,
            "night_yolo": night_yolo, "face_models": FACE_MODELS, "sensitivity": cfg.SENSITIVITY_LEVEL, "scenario": SCENARIO, "device": DEVICE,
            "seeds": [cfg.BASE_SEED + r for r in range(1, REPEATS + 1)]}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
bad = [y for y in [*YOLO, *filter(None, night_yolo.values())] if y not in yolo_all]
assert not bad, f"Nieznane modele YOLO: {bad}. Dostępne: {list(yolo_all)}"
raw = out_dir / "raw"
raw.mkdir(exist_ok=True)
print("Wyniki:", out_dir, "· YOLO (dzień → noc):", {y: night_yolo.get(y) or y for y in YOLO})
'''),
        md("## 2. Nagrania kamer"),
        code('''
sequences, warnings = discover(cfg.DATASET_DIR)
scenario = cfg.SCENARIOS[SCENARIO]
probe_seqs = scenario_sequences(sequences, scenario, "probe")
assert probe_seqs, "Brak sekwencji testowych — uruchom NB01"
if max(CAMERAS) > len(probe_seqs):
    print(f"uwaga: kamer ({max(CAMERAS)}) więcej niż sekwencji ({len(probe_seqs)}) — część się powtórzy")
print(f"{len(probe_seqs)} sekwencji:", ", ".join(s.name for s in probe_seqs))
'''),
        md("## 3. Klatki nocne do `cache/night/` (jednorazowo)"),
        code('''
if "night" in CONDITIONS:
    used = {probe_seqs[(i + r) % len(probe_seqs)].name for r in range(1, REPEATS + 1) for i in range(max(CAMERAS))}
    lt.prepare_night_cache([s for s in probe_seqs if s.name in used])
    print("Cache nocny gotowy:", lt.NIGHT_CACHE)
'''),
        md("""
## 4. Funkcja jednego kawałka

`run_load(yolo, face_model, runs, conditions, cameras)` ładuje modele (raz na parę YOLO + model twarzy), buduje galerię
domowników dla przebiegu i odtwarza scenariusze, które nie mają jeszcze pliku `.done`.
"""),
        code('''
_models = {}

def _load_models(yolo_name, fm):
    if (yolo_name, fm) not in _models:
        lock = threading.Lock()          # wspólna blokada YOLO + DeepFace, jak w bootstrap.py
        night = night_yolo.get(yolo_name)
        det = YoloDetector(str(yolo_all[yolo_name]), lock=lock, **cfg.detector_kwargs(yolo_all[night] if night else None))
        det.load()
        emb = FaceEmbedder(fm, cfg.DEEPFACE_BACKEND, lock=lock)
        emb.load()
        _models.clear()                  # jedna para modeli w pamięci naraz
        _models[(yolo_name, fm)] = (det, emb)
    return _models[(yolo_name, fm)]

def run_load(yolo_name, fm, runs=None, conditions=None, cameras=None):
    detector, embedder = _load_models(yolo_name, fm)
    for run in runs or range(1, REPEATS + 1):
        seed = cfg.BASE_SEED + run
        plan = make_plan(sequences, run, seed, cfg.FRAME_STEP, HOUSEHOLD, None, scenario)
        gallery = None
        for condition in conditions or CONDITIONS:
            for n in cameras or CAMERAS:
                tag = f"{condition}_{yolo_name.replace('/', '-')}_{fm}_run{run}_cams{n}"
                if (raw / f"{tag}.done").exists():
                    print(f"{tag}: już policzone — pomijam")
                    continue
                if gallery is None:
                    gallery = {}
                    for pid, crops in enroll_crops(plan, sequences, detector).items():
                        vec = embed_gallery(crops, embedder, cfg.USE_AUGMENTATION)
                        if vec is not None:
                            gallery[pid] = vec
                factory = lambda g=gallery: MonitoringPipeline(
                    detector, embedder, FaceMatcher(cfg.face_threshold(fm)), lambda: g,
                    min_face_size=cfg.MIN_FACE_SIZE, face_margin=cfg.FACE_CROP_MARGIN,
                    max_faces_per_frame=cfg.MAX_FACES_PER_FRAME, ai_hold_seconds=cfg.AI_HOLD_SECONDS,
                    motion_detector_factory=lambda: MotionDetector(cfg.MOTION_DIFF_THRESHOLD, cfg.PROFILE.motion_min_area_ratio))
                base = {"condition": condition, "yolo": yolo_name, "face_model": fm, "run": run, "seed": seed, "cameras": n}
                ts = time.perf_counter()
                frames, captures, events, system = lt.run_scenario(
                    n, condition, factory, probe_seqs, run, set(plan.household), MAX_FPS, DURATION, base)
                lt._write_csv(raw / f"frames_{tag}.csv", frames)
                lt._write_csv(raw / f"capture_{tag}.csv", captures)
                lt._write_csv(raw / f"events_{tag}.csv", events)
                lt._write_csv(raw / f"system_{tag}.csv", system)
                (raw / f"{tag}.done").write_text("ok", encoding="utf-8")
                fps = np.mean([c["analyzed"] / c["duration_s"] for c in captures])
                print(f"{tag}: {fps:.1f} kl./s na kamerę ({time.perf_counter() - ts:.0f} s)")
'''),
        md("## 5a. Kawałek: dzień, 1 przebieg (przykład)"),
        code('''
run_load(YOLO[0], FACE_MODELS[0], runs=[1], conditions=["day"])
'''),
        md("## 5b. Wszystko, co zostało"),
        code('''
t0 = time.perf_counter()
for y in YOLO:
    for fm in FACE_MODELS:
        run_load(y, fm)
meta["finished"] = datetime.now().isoformat(timespec="seconds")
meta["duration_min"] = round((time.perf_counter() - t0) / 60, 1)
meta["hardware"] = " · ".join([platform.platform(), platform.processor() or platform.machine(),
                               f"{os.cpu_count()} wątków CPU", lt._gpu_name()])
(out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
'''),
        md("## 6. Raport"),
        code('''
report = build_load_report(out_dir)
print(report)
show_md(report)
show_charts(out_dir / "charts")
'''),
    ]


# ==========================================================================================
# NB04b — test obciążenia, część 2: ONNX na GPU (load_test.py --engine onnx-gpu)
# ==========================================================================================
def nb04b():
    return [
        md("""
# 04b · Test obciążenia, część 2: YOLO i SFace w ONNX na GPU

Ten sam test co w `NB04_Test_obciazenia.ipynb`, ale **obie sieci (YOLO i SFace) działają w ONNX Runtime w całości na karcie**
(CUDA). Odpowiednik `load_test.py --engine onnx-gpu`.

- Ustawienia (kamery, dzień/noc, przebiegi, modele) są brane z ukończonej części 1, której **nie trzeba powtarzać**.
- Sesje ONNX nie mogą przejść na procesor: gdy któraś operacja nie działa na karcie, test kończy się błędem.
- Na procesorze zostają odczyt klatek, detekcja ruchu, skalowanie obrazu i wycinanie twarzy (jak w części 1).
- Na końcu powstaje porównanie PyTorch → ONNX.

Zamknij pozostałe notatniki (ich kernele) i aplikację Guardian, bo zaniżą wyniki. Test trwa mniej więcej tyle, co część 1.
"""),
        code(SETUP),
        code(SHOW_HELPERS),
        md("## 1. Konfiguracja"),
        code('''
BASE_DIR = None      # folder części 1, np. cfg.RESULTS_DIR / "load_2026-12-01_0851"; None = najnowszy ukończony test PyTorch
RESUME_DIR = None    # przerwany test ONNX, np. cfg.RESULTS_DIR / "load_2026-12-01_1200_onnx_gpu"

import load_test as lt
from load_report import build_engine_comparison
%matplotlib inline

if RESUME_DIR:
    RESUME_DIR = Path(RESUME_DIR)
    resume_meta = json.loads((RESUME_DIR / "meta.json").read_text(encoding="utf-8"))
    assert resume_meta.get("engine") == "onnx-gpu", f"{RESUME_DIR} to nie jest test ONNX na GPU"
    base_dir = cfg.RESULTS_DIR / resume_meta["like"]
else:
    base_dir = Path(BASE_DIR) if BASE_DIR else lt.latest_base_run()
assert base_dir is not None, "Brak ukończonej części 1 — najpierw uruchom NB04"
base_meta = json.loads((base_dir / "meta.json").read_text(encoding="utf-8"))
print("Część 1 (PyTorch):", base_dir.name, "· ukończona:", base_meta.get("finished"))
print("Kamery:", base_meta["cameras"], "· warunki:", base_meta["conditions"], "· przebiegi:", base_meta["repeats"])
print("YOLO:", base_meta["yolo_models"], "· noc:", base_meta.get("night_yolo"), "· twarze:", base_meta["face_models"])
'''),
        md("## 2. Kontrola ONNX Runtime na GPU (pakiet bez zmian, dostępna CUDA)"),
        code('''
import onnx_gpu
onnx_gpu.check_environment()
print("ONNX Runtime na GPU: OK")
'''),
        md("""
## 3. Test

Każdy pomiar jest zapisywany od razu. Po przerwaniu zrestartuj kernel, wpisz folder testu w `RESUME_DIR` i uruchom
wszystkie komórki. Za pierwszym razem modele YOLO są eksportowane do `cache/onnx_gpu/`.
"""),
        code('''
out_dir = lt.main(["--resume", str(RESUME_DIR)] if RESUME_DIR else ["--engine", "onnx-gpu", "--like", str(base_dir)])
'''),
        md("## 4. Porównanie PyTorch → ONNX na GPU"),
        code('''
report = build_engine_comparison(base_dir, out_dir)
print(report)
show_md(report)
show_charts(out_dir / "charts", "P*.png", width=1200)
'''),
        md("## 5. Pełny raport i wykresy części 2"),
        code('''
show_md(out_dir / "LOAD_RAPORT.md")
show_charts(out_dir / "charts", "L*.png")
'''),
    ]


# ==========================================================================================
# NB05 — benchmark czasowy ONNX (onnx_benchmark.py)
# ==========================================================================================
def nb05():
    return [
        md("""
# 05 · Benchmark czasowy: modele bazowe vs ONNX

Odpowiednik `onnx_benchmark.py`. YOLO: `.pt` GPU/CPU vs ONNX Runtime GPU/CPU (opcjonalnie FP16).
Modele twarzy: SFace (model aplikacji) — OpenCV DNN na CPU vs ten sam plik `.onnx` w ONNX Runtime CPU/GPU;
modele Keras (Facenet512 itd., opcjonalnie) — Keras na CPU vs ONNX Runtime CPU/GPU. Podmieniany jest tylko `forward` modelu.
Tabela „Cały pipeline” liczy się z modelami z `FACE_MODELS`, wersja „jak w aplikacji” = YOLO `.pt` GPU + SFace OpenCV CPU.

Wymagania (jednorazowo): `pip install onnx onnxruntime-gpu` oraz `pip install tf2onnx --no-deps`.
Eksporty trafiają do `cache/onnx/` — folder `models/` się nie zmienia.
"""),
        code(SETUP),
        code(SHOW_HELPERS),
        md("## 1. Konfiguracja"),
        code('''
from types import SimpleNamespace
YOLO = list(cfg.PRESELECTED_YOLO)
FACE_MODELS = ["SFace"]                       # model aplikacji; do porównania można dopisać "Facenet512", "Facenet"
FRAMES = 200                                  # klatek do pomiaru YOLO (tyle samo wycinków twarzy)
REPEATS = 3
FP16 = False                                  # dodatkowo YOLO ONNX FP16 na GPU
args = SimpleNamespace(repeats=REPEATS, fp16=FP16, frames=FRAMES)

import traceback
import onnx_benchmark as ob
from chokepoint import discover
from progress import stamp
%matplotlib inline

out_dir = cfg.RESULTS_DIR / ("onnx_" + datetime.now().strftime("%Y-%m-%d_%H%M"))
(out_dir / "tables").mkdir(parents=True, exist_ok=True)
log_lines, rows = [], []

def log(msg):
    print(f"[{stamp()}] {msg}", flush=True)
    log_lines.append(msg)

try:
    import torch
    gpu_ok = torch.cuda.is_available()
    gpu = torch.cuda.get_device_name(0) if gpu_ok else "brak"
except Exception:  # noqa: BLE001
    gpu_ok, gpu = False, "brak"
log(f"GPU (PyTorch): {gpu} · ONNX Runtime providers: {ob.ort_providers() or 'onnxruntime niezainstalowany'}")
print("Wyniki:", out_dir)
'''),
        md("## 2. Próbka klatek"),
        code('''
sequences, _ = discover(cfg.DATASET_DIR)
frames = ob.sample_frames(sequences, FRAMES)
yolo_all = cfg.available_yolo_models()
print(f"{len(frames)} klatek")
'''),
        md("## 3. YOLO: .pt vs ONNX (każdy model osobno — można przerwać między modelami)"),
        code('''
for name in YOLO:
    if name not in yolo_all:
        log(f"YOLO {name}: brak modelu — pomijam")
        continue
    if any(r.get("model") == name for r in rows):
        log(f"YOLO {name}: już zmierzony — pomijam")
        continue
    log(f"YOLO {name}")
    rows += ob.bench_yolo(name, yolo_all[name], frames, args, gpu_ok, log)
    pd.DataFrame(rows).to_csv(out_dir / "tables" / "onnx_runs.csv", index=False)
'''),
        md("## 4. Wycinki twarzy do pomiaru DeepFace (z domyślnego YOLO aplikacji)"),
        code('''
from ai.yolo_detector import YoloDetector
det = YoloDetector(str(yolo_all.get(cfg.DEFAULT_YOLO, next(iter(yolo_all.values())))), confidence=cfg.YOLO_CONFIDENCE)
det.load()
crops = ob.face_crops(frames, det, FRAMES)
faces_per_frame = float(np.mean([sum(1 for _ in det.detect(f)[1][: cfg.MAX_FACES_PER_FRAME]) for f in frames[:50]]))
log(f"Wycinków twarzy do pomiaru: {len(crops)} · głów na klatkę: {faces_per_frame:.2f}")
'''),
        md("## 5. Modele twarzy: wersja bazowa (SFace: OpenCV, reszta: Keras) vs ONNX"),
        code('''
for name in FACE_MODELS:
    if name not in ob.FACE_SUPPORTED:
        log(f"DeepFace {name}: brak wersji ONNX dla tego modelu — pomijam")
        continue
    log(f"DeepFace {name}")
    try:
        rows += ob.bench_face(name, crops, args, gpu_ok, log)
    except Exception:  # noqa: BLE001
        log(traceback.format_exc())
    pd.DataFrame(rows).to_csv(out_dir / "tables" / "onnx_runs.csv", index=False)
'''),
        md("## 6. Raport"),
        code('''
meta = {"finished": datetime.now().isoformat(timespec="seconds"), "frames": len(frames), "crops": len(crops),
        "faces_per_frame": faces_per_frame, "repeats": REPEATS,
        "hardware": f"{platform.platform()} · {platform.processor()} · {os.cpu_count()} wątków CPU · GPU: {gpu}",
        "onnxruntime_providers": ob.ort_providers()}
(out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
(out_dir / "log.txt").write_text("\\n".join(log_lines), encoding="utf-8")
report = ob.build_onnx_report(out_dir, faces_per_frame)
show_md(report)
show_charts(out_dir / "charts")
'''),
    ]


# ==========================================================================================
# NB06 — ilustracje do prezentacji (visualize.py)
# ==========================================================================================
def nb06():
    return [
        md("""
# 06 · Ilustracje do prezentacji

Odpowiednik `visualize.py`. Dla przykładowych klatek (domownik i obcy, dzień i noc): ramki YOLO, wycinek, który trafia
do DeepFace, embedding z odległościami do domowników. Panele są zapisywane w `results/screenshots/` i pokazywane poniżej.
"""),
        code(SETUP),
        md("## 1. Konfiguracja"),
        code('''
SCENARIO = cfg.DEFAULT_SCENARIO
YOLO_NAME = cfg.APP_YOLO             # model aplikacji na całą dobę
NIGHT_YOLO = "brak"                  # "brak" = jeden model w dzień i w nocy (jak aplikacja), "auto" = wersja -night, albo nazwa
FACE_MODEL = cfg.DEFAULT_FACE_MODEL
EXAMPLES = 4                         # połowa domownicy, połowa obcy
CONDITIONS = ["day", "night"]
SEQUENCE, FRAME = None, None         # konkretna klatka, np. "P1E_S3_C2", 1520
OUT = cfg.RESULTS_DIR / "screenshots"

import cv2
import visualize as vz
from chokepoint import build_passes, discover, read_image
from night import DEFAULT_NIGHT, frame_seed, simulate_night
from runner import embed_gallery, enroll_crops, make_plan, scenario_sequences
from ai.face_embedder import FaceEmbedder
from ai.face_matcher import FaceMatcher
from ai.pipeline import MonitoringPipeline
from ai.types import FaceStatus, box_contains_point, compute_verdict, crop_box, group_subjects
from ai.yolo_detector import YoloDetector
from report import plt
%matplotlib inline
'''),
        md("## 2. Modele i galeria domowników"),
        code('''
scenario = cfg.SCENARIOS[SCENARIO]
yolo_all = cfg.available_yolo_models()
night_yolo = cfg.resolve_night_yolo(YOLO_NAME, NIGHT_YOLO, yolo_all)
detector = YoloDetector(str(yolo_all[YOLO_NAME]), **cfg.detector_kwargs(yolo_all[night_yolo] if night_yolo else None))
detector.load()
embedder = FaceEmbedder(FACE_MODEL, cfg.DEEPFACE_BACKEND)
embedder.load()
threshold = cfg.face_threshold(FACE_MODEL)

sequences, _ = discover(cfg.DATASET_DIR)
plan = make_plan(sequences, 1, cfg.BASE_SEED + 1, cfg.FRAME_STEP, cfg.HOUSEHOLD_SIZE, None, scenario)
crops = enroll_crops(plan, sequences, detector)
gallery = {pid: v for pid, c in crops.items() if (v := embed_gallery(c, embedder, cfg.USE_AUGMENTATION)) is not None}
pipeline = MonitoringPipeline(detector, embedder, FaceMatcher(threshold), lambda: gallery,
                              min_face_size=cfg.MIN_FACE_SIZE, face_margin=cfg.FACE_CROP_MARGIN,
                              max_faces_per_frame=cfg.MAX_FACES_PER_FRAME)
single = FaceMatcher(float("inf"))
print(f"Domownicy w galerii: {len(gallery)} · próg {threshold}")
'''),
        md("## 3. Wybór klatek (z każdego przejścia klatka z najlepiej widoczną twarzą)"),
        code('''
pick_person = {}
if SEQUENCE:
    picks = [(SEQUENCE, FRAME or max(sequences[SEQUENCE].gt, key=lambda n: sequences[SEQUENCE].gt[n][0].eye_distance))]
else:
    rng = np.random.default_rng(cfg.BASE_SEED)
    hh, st = [], []
    for s in scenario_sequences(sequences, scenario, "probe"):
        for p in build_passes(s, cfg.PASS_GAP_FRAMES):
            best = max(p.frames, key=lambda n: next(f.eye_distance for f in s.gt[n] if f.person_id == p.person_id))
            (hh if p.person_id in plan.household else st).append((s.name, best))
            pick_person[(s.name, best)] = p.person_id
    k = max(1, EXAMPLES // 2)
    picks = [hh[i] for i in rng.choice(len(hh), min(k, len(hh)), replace=False)] + \\
            [st[i] for i in rng.choice(len(st), min(k, len(st)), replace=False)]
print(picks)
'''),
        md("## 4. Ilustracje"),
        code('''
pair = YOLO_NAME.replace("/", "-") + (f"+{night_yolo.replace('/', '-')}" if night_yolo else "")
out = OUT / f"{SCENARIO}_{pair}_{FACE_MODEL}"
out.mkdir(parents=True, exist_ok=True)
for seq_name, n in picks:
    seq = sequences[seq_name]
    gt = seq.gt.get(n, [None])[0]
    if pick_person.get((seq_name, n)):
        gt = next((f for f in seq.gt[n] if f.person_id == pick_person[(seq_name, n)]), gt)
    for cond in CONDITIONS:
        frame = read_image(seq.frame_files[n])
        if cond == "night":
            frame = simulate_night(frame, frame_seed(cfg.BASE_SEED + 1, seq.name, n), DEFAULT_NIGHT)
        persons, heads = detector.detect(frame)
        used_yolo = night_yolo if detector.last_mode == "night" else YOLO_NAME
        results = pipeline._recognize_faces(frame, heads)
        verdict = compute_verdict(True, group_subjects(persons, results))
        point = gt.eye_center if gt else None
        idx = next((i for i, h in enumerate(heads) if point and box_contains_point(h.box, point)), None)
        stem = f"{seq_name}_{n:08d}_{cond}"
        role = "domownik" if gt and gt.person_id in plan.household else "obcy"
        det_img = vz.draw_detections(frame, persons, results, point)
        cv2.putText(det_img, f"{seq_name} kl.{n} | {role} {gt.person_id if gt else ''} | werdykt: {verdict.value}",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        vz.save_png(out / f"{stem}_1_detekcja.png", det_img)
        if idx is None:
            print(f"{stem}: YOLO nie wykrył głowy tej osoby — tylko detekcja")
            display(Image(filename=str(out / f"{stem}_1_detekcja.png"), width=700))
            continue
        crop = crop_box(frame, heads[idx].box, cfg.FACE_CROP_MARGIN).copy()
        vz.save_png(out / f"{stem}_2_wycinek.png", cv2.resize(crop, (crop.shape[1] * 3, crop.shape[0] * 3), interpolation=cv2.INTER_NEAREST))
        vec = embedder.embed(crop) if results[idx].status is not FaceStatus.UNREADABLE else None
        distances = sorted(((pid, single.match(vec, {pid: g})[1]) for pid, g in gallery.items()), key=lambda x: x[1]) if vec is not None else []
        ref = crops.get(distances[0][0], [None])[0] if distances else None
        caption = (f"{seq_name}, klatka {n}, {'noc (symulacja)' if cond == 'night' else 'dzień'} · prawdziwa osoba: "
                   f"{gt.person_id if gt else '?'} ({role}) · YOLO {used_yolo} + {FACE_MODEL}")
        fig = vz.embedding_figure(crop, vec, distances, threshold, results[idx], FACE_MODEL, ref, caption=caption)
        fig.savefig(out / f"{stem}_3_embedding.png", dpi=170); plt.close(fig)
        fig = vz.embedding_figure(crop, vec, distances, threshold, results[idx], FACE_MODEL, ref, frame_img=det_img, caption=caption)
        fig.savefig(out / f"{stem}_panel.png", dpi=170); plt.close(fig)
        print(f"{stem}: {role} {gt.person_id if gt else ''} → {results[idx].status.value} {results[idx].name or ''} (d={results[idx].distance})")
        display(Image(filename=str(out / f"{stem}_panel.png"), width=1000))
print("Zapisano w:", out)
'''),
    ]


NOTEBOOKS = {
    "NB01_Dane_i_szacowanie.ipynb": nb01,
    "NB02_Benchmark_jakosci.ipynb": nb02,
    "NB03_Statystyki_komponentow.ipynb": nb03,
    "NB04_Test_obciazenia.ipynb": nb04,
    "NB04b_Test_obciazenia_ONNX_GPU.ipynb": nb04b,
    "NB05_ONNX.ipynb": nb05,
    "NB06_Ilustracje.ipynb": nb06,
}

KERNEL = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
          "language_info": {"name": "python", "version": "3.11.9"}}


def main():
    """Bez argumentów: wszystkie notatniki (UWAGA: kasuje zapisane w nich wyniki); z argumentami: tylko podane pliki."""
    import sys
    unknown = [n for n in sys.argv[1:] if n not in NOTEBOOKS]
    if unknown:
        sys.exit(f"Nieznane notatniki: {unknown}. Dostępne: {list(NOTEBOOKS)}")
    for name, build in NOTEBOOKS.items():
        if sys.argv[1:] and name not in sys.argv[1:]:
            continue
        nb = nbf.v4.new_notebook(cells=build(), metadata=KERNEL)
        nbf.validate(nb)
        nbf.write(nb, OUT_DIR / name)
        print("zapisano", OUT_DIR / name)


if __name__ == "__main__":
    main()
