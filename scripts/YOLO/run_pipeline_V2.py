"""Automatyczny ciąg po treningu dziennym V2 (bez nadzoru):

  1. czeka, aż YOLO_Training_V2.ipynb skończy wszystkie 8 modeli (best.pt w models/YOLO + walidacja_V2.csv
     albo GPU bezczynne przez 15 min) i aż zwolni się pamięć karty (kernel Jupytera nie jest ruszany),
  2. YOLO_Night_FineTuning_V2.ipynb  (wykonanie kopii: YOLO_Night_FineTuning_V2_wykonany.ipynb),
  3. tylko gdy 2. się udało: YOLO_Summary_Of_Results_V2.ipynb (kopia _wykonany),
  4. porównanie miarami aplikacji: output/porownanie_V1_V2_2026-12-09/porownaj_V2_all.py,
  5. Benchmark_ChokePoint/component_benchmark.py (YOLO i wycięcie, 8 modeli V2: 4 bazowe + 4 nocne),
  6. Benchmark_ChokePoint/run_benchmark.py (benchmark jakości całego systemu, 8 modeli V2, SFace).

Każdy krok to osobny proces, GPU używane po kolei. Błąd kroku zatrzymuje ciąg (log + status).
Ponowne uruchomienie pomija kroki zakończone (plik .done w output/pipeline_V2/).

    python scripts/YOLO/run_pipeline_V2.py            # pełny ciąg
    python scripts/YOLO/run_pipeline_V2.py --dry-run  # tylko sprawdzenie warunków i planu

Po treningu dziennym, gdy GPU jest bezczynne, a kernel Jupytera (VS Code) dalej trzyma pamięć karty, ciąg zamyka
ten kernel (shutdown_request przez jego plik połączenia, jak przycisk „Shutdown”). Tylko kernel trzymający GPU
z największym czasem CPU, czyli ten, który trenował.

Po każdym etapie commit na gałęzi claude/project-thread-peegoh i push do origin (wyniki i modele na innym komputerze).
Commit idzie przez osobny indeks git: bieżąca gałąź, indeks i pliki robocze nie są zmieniane. Z modeli trafia tylko
weights/best.pt (+ args.yaml, results.csv, wykresy), bez last.pt, runs/ i zdjęć zbiorów. Nieudany push jest
ponawiany przy następnym etapie i nie zatrzymuje ciągu.

Log: scripts/YOLO/output/pipeline_V2.log, stan: scripts/YOLO/output/pipeline_V2_status.txt
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

YOLO_DIR = Path(__file__).resolve().parent
ROOT = YOLO_DIR.parents[1]
BENCH = ROOT / "scripts" / "Benchmark_ChokePoint"
MODELS = ROOT / "models" / "YOLO"
OUT = YOLO_DIR / "output"
STATE = OUT / "pipeline_V2"
LOG = OUT / "pipeline_V2.log"
STATUS = OUT / "pipeline_V2_status.txt"
CMP = OUT / "porownanie_V1_V2_2026-12-09" / "porownaj_V2_all.py"

DAY = ["yolo26m", "yolov8m", "yolo26s", "yolov8n", "yolo11m", "yolov10m", "yolo11s", "yolov10s"]
NIGHT = ["yolo26m", "yolov8m", "yolo26s", "yolov8n"]
POLL_S = 300
VRAM_FREE_BELOW_MIB = 3000          # bezczynna karta: ok. 0,9–1,5 GB (pulpit); więcej = coś trzyma pamięć
STAMP = datetime.now().strftime("%Y-%m-%d_%H%M")


def log(msg: str):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def status(s: str):
    STATUS.write_text(f"{datetime.now():%Y-%m-%d %H:%M:%S} {s}\n", encoding="utf-8")
    log(f"STATUS: {s}")


def gpu() -> tuple[int, int]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout.strip().splitlines()[0]
        mem, util = (int(x) for x in out.split(","))
        return mem, util
    except Exception:
        return -1, -1


def day_models() -> dict[str, Path | None]:
    return {b: next(iter(sorted(MODELS.glob(f"{b}_V2_S12000_*/weights/best.pt"))), None) for b in DAY}


def day_done() -> tuple[bool, str]:
    dm = day_models()
    missing = [b for b, p in dm.items() if p is None]
    if missing:
        return False, f"brak modeli dziennych: {missing}"
    newest = max(p.stat().st_mtime for p in dm.values())
    val = MODELS / "walidacja_V2.csv"
    if val.exists() and val.stat().st_mtime >= newest:
        return True, "8 modeli + walidacja_V2.csv"
    return False, "8 modeli są, czekam na walidację (komórka 6) albo bezczynne GPU"


def wait_for_day(dry: bool):
    idle_polls = 0
    while True:
        ok, why = day_done()
        mem, util = gpu()
        if ok:
            log(f"Trening dzienny zakończony ({why}); GPU {mem} MiB, {util}%")
            return True
        if "8 modeli są" in why:
            idle_polls = idle_polls + 1 if 0 <= util < 10 else 0
            if idle_polls >= 3:
                log(f"8 modeli są i GPU bezczynne od 15 min ({mem} MiB) — uznaję trening dzienny za zakończony")
                return True
        if dry:
            log(f"[dry-run] warunek dzienny: NIE ({why}); GPU {mem} MiB, {util}%")
            return False
        status(f"CZEKAM_NA_TRENING_DZIENNY ({why}; GPU {mem} MiB, {util}%)")
        time.sleep(POLL_S)


def wait_for_vram(dry: bool):
    while True:
        mem, util = gpu()
        if 0 <= mem < VRAM_FREE_BELOW_MIB and util < 20:
            return True
        if dry:
            log(f"[dry-run] pamięć GPU: {mem} MiB, {util}% (próg {VRAM_FREE_BELOW_MIB} MiB)")
            return False
        status(f"CZEKAM_NA_VRAM: GPU {mem} MiB, {util}% — zrestartuj/zamknij kernel Jupytera, który trzyma pamięć karty")
        time.sleep(POLL_S)


# --- zamknięcie kernela treningu -------------------------------------------------------------------------------
def gpu_compute_pids() -> list[int]:
    out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, errors="replace").stdout
    pids = []
    for line in out.splitlines():
        parts = line.split()
        # | 0 N/A N/A  22396  C  ...python.exe  N/A |
        if len(parts) > 6 and parts[0] == "|" and parts[5] == "C" and parts[4].isdigit():
            pids.append(int(parts[4]))
    return pids


def proc_info(pid: int) -> tuple[str, float]:
    ps = ("$p = Get-CimInstance Win32_Process -Filter 'ProcessId=%d'; if ($p) { $p.CommandLine; "
          "($p.KernelModeTime + $p.UserModeTime) / 1e7 }") % pid
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True,
                         errors="replace").stdout.strip().splitlines()
    if len(out) < 2:
        return "", 0.0
    return out[0], float(out[-1].replace(",", "."))


def shutdown_training_kernel() -> bool:
    """Zamyka kernel ipykernel trzymający GPU (ten z największym czasem CPU). True = coś zamknięto."""
    import re
    kernels = []
    for pid in gpu_compute_pids():
        cmd, cpu = proc_info(pid)
        m = re.search(r"--f=(\S+?\.json)", cmd)
        if "ipykernel" in cmd and m:
            kernels.append((cpu, pid, m.group(1)))
    if not kernels:
        log("nie znalazłem kernela Jupytera na GPU — czekam dalej")
        return False
    cpu, pid, conn = max(kernels)
    log(f"zamykam kernel Jupytera pid {pid} (CPU {cpu / 3600:.1f} h, {conn}); pozostałe na GPU: "
        f"{[k[1] for k in kernels if k[1] != pid]}")
    try:
        from jupyter_client import BlockingKernelClient
        kc = BlockingKernelClient(connection_file=conn)
        kc.load_connection_file()
        kc.start_channels()
        kc.shutdown()
        kc.stop_channels()
    except Exception as e:
        log(f"shutdown_request nie zadziałał: {e}")
    for _ in range(12):
        time.sleep(5)
        if pid not in gpu_compute_pids():
            log("kernel zamknięty, pamięć karty zwolniona")
            return True
    log(f"kernel nie zamknął się po 60 s — kończę proces {pid}")
    subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
    return True


# --- commit i push ---------------------------------------------------------------------------------------------
BRANCH = "refs/heads/claude/project-thread-peegoh"
TRAILER = "\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n"


def git(*args, env=None, check=True) -> str:
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env=env)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args[:3])}: {r.stderr.strip()[:500]}")
    return r.stdout.strip()


def model_files(pattern: str) -> list[Path]:
    files = []
    for d in sorted(MODELS.glob(pattern)):
        if d.is_dir() and (d / "weights" / "best.pt").exists():
            files += [f for f in d.rglob("*") if f.is_file() and f.name != "last.pt"]
    return files


def commit_push(title: str, body: str, paths: list[Path], force: list[Path] = ()) -> bool:
    """Commit na BRANCH przez osobny indeks (bez zmiany bieżącej gałęzi i plików roboczych), potem push."""
    import os
    try:
        env = {**os.environ, "GIT_INDEX_FILE": str(STATE / "git_index")}
        parent = git("rev-parse", "--verify", "-q", BRANCH, check=False) or git("rev-parse", "HEAD")
        git("read-tree", parent, env=env)
        rel = lambda ps: [str(p.relative_to(ROOT)) for p in ps if p.exists()]
        for group, extra in ((rel(paths), []), (rel(force), ["-f"])):
            for i in range(0, len(group), 100):
                git("add", *extra, "--", *group[i:i + 100], env=env)
        tree = git("write-tree", env=env)
        if tree == git("rev-parse", parent + "^{tree}"):
            log(f"commit „{title}”: brak zmian")
        else:
            msg = title + "\n\n" + body.strip() + TRAILER
            commit = subprocess.run(["git", "commit-tree", tree, "-p", parent, "-F", "-"], cwd=ROOT, input=msg,
                                    capture_output=True, text=True, encoding="utf-8").stdout.strip()
            if not commit:
                raise RuntimeError("git commit-tree nie zwrócił commita")
            git("update-ref", BRANCH, commit, git("rev-parse", "--verify", "-q", BRANCH, check=False))
            log(f"commit {commit[:9]} „{title}” na {BRANCH.split('/', 2)[2]}")
    except Exception as e:
        log(f"BŁĄD commitu „{title}”: {e}")
        return False
    for attempt in range(4):
        r = subprocess.run(["git", "push", "-u", "origin", f"{BRANCH}:{BRANCH}"], cwd=ROOT, capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=3600)
        if r.returncode == 0:
            log(f"push OK: origin/{BRANCH.split('/', 2)[2]}")
            return True
        log(f"push nieudany (próba {attempt + 1}): {r.stderr.strip()[-300:]}")
        time.sleep(30 * 2 ** attempt)
    log("push nie wyszedł — spróbuję przy następnym etapie")
    return False


def shutdown_windows(pushed: bool) -> None:
    msg = ("Praca zakonczona, commit wypchniety." if pushed else
           "Praca zakonczona, ale commit/push sie nie udal (szczegoly w pipeline_V2.log).")
    r = subprocess.run(["shutdown", "/s", "/t", "300", "/c", msg + " Wylaczenie za 5 min (anuluj: shutdown /a)."],
                       capture_output=True, text=True, errors="replace")
    log(f"shutdown za 5 min: kod {r.returncode} {r.stderr.strip()}")


CMP_DIR = CMP.parent


def cmp_files() -> list[Path]:
    keep = {".py", ".csv", ".md", ".yaml", ".txt", ".json"}
    files = [f for f in CMP_DIR.rglob("*") if f.is_file() and f.suffix in keep
             and not any(part.startswith("runs") for part in f.relative_to(CMP_DIR).parts)]
    return files + [CMP_DIR / "wagi" / "V2b_best.pt"]


def run_notebook(name: str) -> bool:
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError
    src = YOLO_DIR / name
    dst = YOLO_DIR / name.replace(".ipynb", "_wykonany.ipynb")
    nb = nbformat.read(src, as_version=4)
    client = NotebookClient(nb, timeout=None, kernel_name="python3", allow_errors=False,
                            resources={"metadata": {"path": str(YOLO_DIR)}})
    ok = True
    try:
        client.execute()
    except CellExecutionError as e:
        ok = False
        log(f"BŁĄD w {name}: {str(e).splitlines()[-1] if str(e) else e}")
    except Exception as e:  # np. śmierć kernela
        ok = False
        log(f"BŁĄD w {name}: {type(e).__name__}: {e}")
    finally:
        nbformat.write(nb, dst)
        log(f"zapisano wykonany notatnik: {dst.name}")
    return ok


def run_cmd(cmd: list[str], cwd: Path) -> bool:
    with LOG.open("a", encoding="utf-8") as f:
        proc = subprocess.Popen([sys.executable, "-u", *cmd], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace", env={**__import__("os").environ,
                                                                                    "PYTHONIOENCODING": "utf-8"})
        for line in proc.stdout:
            if "\r" in line:
                line = line.split("\r")[-1]
            f.write("    " + line)
            f.flush()
        return proc.wait() == 0


def check_bench_models() -> bool:
    """Benchmark bierze modele po nazwie (pierwszy człon folderu); musi trafić w V2, nie w V1."""
    code = ("import sys; sys.path.insert(0, r'%s'); import bench_config as c; a = c.available_yolo_models(); "
            "[print(k, a.get(k)) for k in c.PRESELECTED_YOLO]") % BENCH
    out = subprocess.run([sys.executable, "-c", code], cwd=BENCH, capture_output=True, text=True, encoding="utf-8",
                         errors="replace").stdout
    log("modele benchmarku:\n" + "\n".join("    " + l for l in out.strip().splitlines()))
    lines = [l for l in out.strip().splitlines() if l]
    bad = [l for l in lines if "_V2_" not in l]
    if bad or len(lines) != 8:
        log(f"BŁĄD: benchmark nie wskazuje 8 modeli V2: {bad}")
        return False
    return True


NIGHT_BASES = ["yolo26m", "yolov8m", "yolo26s", "yolov8n"]


def wait_for_night() -> bool:
    """Notatnik nocny uruchamia Dawid ręcznie w VS Code; ciąg czeka na 4 modele -night_V2 i bezczynne GPU,
    potem zamyka kernel, który trzyma pamięć karty."""
    idle = 0
    while True:
        missing = [b for b in NIGHT_BASES if not list(MODELS.glob(f"{b}-night_V2_*/weights/best.pt"))]
        mem, util = gpu()
        if not missing:
            idle = idle + 1 if util < 40 else 0   # pulpit sam daje do ok. 25%, trening ok. 97%
            if idle >= 3:
                log(f"fine-tuning nocny zakończony (4 modele -night_V2); GPU {mem} MiB, {util}%")
                if mem >= VRAM_FREE_BELOW_MIB:
                    shutdown_training_kernel()
                return True
        status(f"CZEKAM_NA_TRENING_NOCNY (ręcznie w notatniku; brak: {missing or '-'}; GPU {mem} MiB, {util}%)")
        time.sleep(POLL_S)


STEPS = [
    ("nocny", "Fine-tuning nocny (ręcznie: YOLO_Night_FineTuning_V2.ipynb)", wait_for_night),
    ("podsumowanie", "Podsumowanie V2 (YOLO_Summary_Of_Results_V2.ipynb)", lambda: run_notebook("YOLO_Summary_Of_Results_V2.ipynb")),
    ("porownanie", "Porównanie miarami aplikacji (porownaj_V2_all.py)", lambda: run_cmd([str(CMP)], ROOT)),
    ("modele_benchmarku", "Kontrola: benchmark wskazuje modele V2", check_bench_models),
    ("komponenty", "Benchmark komponentów (component_benchmark.py, YOLO i wycięcie)",
     lambda: run_cmd(["component_benchmark.py", "--levels", "yolo", "crop", "--out", f"results/komponenty_V2_{STAMP}"], BENCH)),
    ("jakosc", "Benchmark jakości systemu (run_benchmark.py)",
     lambda: run_cmd(["run_benchmark.py", "--out", f"jakosc_V2_{STAMP}"], BENCH)),
]


COMMITS = {
    "nocny": ("Fine-tuning nocny V2: 4 modele -night na zbiorze 12 000 (dzień + symulowana noc)",
              "Wagi best.pt, metryki, wykresy uczenia i porównania (walidacja dzień/noc, ChokePoint)\n"
              "dla yolo26m-night, yolov8m-night, yolo26s-night i yolov8n-night; wykonany notatnik.",
              lambda: (model_files("*-night_V2_*"), [YOLO_DIR / "YOLO_Night_FineTuning_V2_wykonany.ipynb",
                                                      YOLO_DIR / "YOLO_Night_FineTuning_V2.ipynb"])),
    "podsumowanie": ("Podsumowanie modeli dziennych V2: tabela i wykresy (comperason_V2)",
                     "Wykonany YOLO_Summary_Of_Results_V2 i wyniki w models/YOLO/comperason_V2.",
                     lambda: ([MODELS / "comperason_V2"], [YOLO_DIR / "YOLO_Summary_Of_Results_V2_wykonany.ipynb"])),
    "porownanie": ("Porównanie V1/V2 miarami aplikacji Guardian (21 modeli)",
                   "ChokePoint (recall głowy dzień/noc, fałszywe głowy, czytelne wycinki), P/R głowy przy 0,45,\n"
                   "AP50 i mAP50-95 na Open Images rozłącznych z treningiem (1381 i 447 z pełnymi etykietami),\n"
                   "kl./s CPU. RAPORT_V2.md i wyniki_aplikacja_V2_all.csv.",
                   lambda: ([], cmp_files())),
    "komponenty": ("Benchmark komponentów ChokePoint dla modeli V2 (YOLO i wpływ wycięcia)",
                   "results/komponenty_V2_*: 4 modele bazowe V2 + 4 nocne V2, dzień i noc, p1 i p2.",
                   lambda: (sorted((BENCH / "results").glob("komponenty_V2_*")), [])),
    "jakosc": ("Benchmark jakości systemu na ChokePoint dla modeli V2",
               "results/jakosc_V2_*: 8 modeli YOLO V2 × SFace, p1 i p2, dzień i noc, 3 przebiegi.",
               lambda: (sorted((BENCH / "results").glob("jakosc_V2_*")), [LOG])),
}


def commit_day():
    ds = ROOT / "datasets" / "Person&Head_DataSet_V2_train12k"
    commit_push("Modele dzienne V2: 8 YOLO na zbiorze 12 000 (Man/Woman/Boy/Girl jako Person)",
                "Wagi best.pt, args.yaml, results.csv i wykresy uczenia 8 modeli *_V2_S12000_*,\n"
                "walidacja_V2.csv, liczności i listy zdjęć zbioru (bez samych zdjęć).",
                model_files("*_V2_S12000_*") + [MODELS / "walidacja_V2.csv", YOLO_DIR / "YOLO_Training_V2.ipynb"],
                [ds / "dataset.yaml", *sorted((ds / "splits").glob("*"))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--shutdown-after-night", action="store_true",
                    help="po fine-tuningu nocnym: commit + push, wyłączenie komputera; bez podsumowania i benchmarków")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    STATE.mkdir(exist_ok=True)
    log(f"=== start ciągu V2 (pid {__import__('os').getpid()}){' [dry-run]' if args.dry_run else ''}")
    dm = day_models()
    log("modele dzienne V2: " + ", ".join(f"{b}={'OK' if p else 'brak'}" for b, p in dm.items()))
    for key, title, _ in STEPS:
        log(f"plan: {key:18s} {'zrobione' if (STATE / (key + '.done')).exists() else 'do zrobienia'}  {title}")
    if not wait_for_day(args.dry_run) and args.dry_run:
        wait_for_vram(True)
        log("[dry-run] koniec — nic nie uruchomiono")
        return
    if args.dry_run:
        wait_for_vram(True)
        log("[dry-run] koniec — nic nie uruchomiono")
        return
    if not (STATE / "dzienne_commit.done").exists():
        status("KROK commit: modele dzienne V2")
        commit_day()
        (STATE / "dzienne_commit.done").write_text(datetime.now().isoformat(), encoding="utf-8")
    for _ in range(0 if (STATE / "dzienne_kernel.done").exists() else 3):  # kernel po Run All trzyma pamięć karty
        mem, util = gpu()
        if 0 <= mem < VRAM_FREE_BELOW_MIB:
            break
        if util < 10:
            shutdown_training_kernel()
        time.sleep(20)
    for key, title, fn in STEPS:
        done = STATE / (key + ".done")
        if done.exists():
            log(f"pomijam (zrobione): {title}")
            continue
        if key != "nocny":
            wait_for_vram(False)
        status(f"KROK {key}: {title}")
        t0 = time.time()
        ok = fn()
        mins = (time.time() - t0) / 60
        if not ok:
            status(f"BLAD w kroku {key} po {mins:.0f} min — ciąg zatrzymany, szczegóły w {LOG.name}")
            commit_push(f"Ciąg V2: błąd w kroku {key} (log)", "Log ciągu do diagnozy.", [], [LOG])
            sys.exit(1)
        done.write_text(datetime.now().isoformat(), encoding="utf-8")
        log(f"OK: {title} ({mins:.0f} min)")
        if key in COMMITS:
            t, body, files = COMMITS[key]
            pushed = False
            try:
                normal, forced = files()
                pushed = commit_push(t, body, normal, forced)
            except Exception as e:
                log(f"BŁĄD commitu/pushu: {type(e).__name__}: {e}")
            if key == "nocny" and args.shutdown_after_night:
                status(f"KONIEC po fine-tuningu nocnym (push: {'OK' if pushed else 'NIEUDANY'}); wyłączam komputer, "
                       "benchmarki ręcznie")
                shutdown_windows(pushed)
                return
    status("KONIEC: wszystkie kroki zakończone")


if __name__ == "__main__":
    main()
