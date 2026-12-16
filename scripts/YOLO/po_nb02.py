"""Po zakończeniu NB02 (results/2026-12-15_2123): czeka na zapis notatnika (Auto Save), commit + push wyników
benchmarków V2 i poprawek, potem wyłączenie komputera (5 min, anuluj: shutdown /a). Log: output/pipeline_V2.log."""
import json, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import run_pipeline_V2 as p

R = p.ROOT
B = R / "scripts" / "Benchmark_ChokePoint"
RUN = B / "results" / "2026-12-15_2123"
KOMP = B / "results" / "komponenty_2026-12-14_1104"
NB = B / "NB02_Benchmark_jakosci.ipynb"
MD = RUN / "PORÓWNANIE_SCENARIUSZY.md"
DEADLINE = time.time() + 14 * 3600


def nb_errors() -> list[str]:
    try:
        nb = json.loads(NB.read_text(encoding="utf-8"))
    except Exception as e:  # zapis w trakcie
        return [f"nie da się odczytać: {e}"]
    return [f"komórka {i}: {o['ename']}" for i, c in enumerate(nb["cells"]) for o in c.get("outputs", [])
            if o.get("output_type") == "error"]


p.log("=== po_nb02: czekam na koniec NB02 (" + RUN.name + ")")
while not MD.exists():
    if time.time() > DEADLINE:
        p.status("po_nb02: NB02 nie skończył się w 14 h — bez commitu i wyłączania")
        sys.exit(1)
    p.status(f"CZEKAM_NA_NB02 (p1 {len(list((RUN / 'p1' / 'raw').glob('*.done')))}/24, "
             f"p2 {len(list((RUN / 'p2' / 'raw').glob('*.done')))}/24)")
    time.sleep(300)
p.log("NB02: raport porównania scenariuszy gotowy; czekam, aż notatnik się zapisze (Auto Save)")
t_md = MD.stat().st_mtime
stable = 0
for _ in range(36):                                  # do 3 h
    time.sleep(300)
    mem, util = p.gpu()
    if NB.stat().st_mtime > t_md + 30 and util < 40 and time.time() - NB.stat().st_mtime > 240:
        stable += 1
        if stable >= 2:
            break
    else:
        stable = 0
p.log(f"notatnik NB02 zapisany {time.strftime('%H:%M', time.localtime(NB.stat().st_mtime))}; błędy: {nb_errors() or 'brak'}")

force = [*RUN.rglob("charts/*.png"), *RUN.glob("*.png"), *KOMP.rglob("charts/*.png"), *KOMP.glob("*/*.png")]
normal = [RUN, KOMP, R / "models" / "YOLO" / "comperason_V2", NB, B / "NB03_Statystyki_komponentow.ipynb",
          R / "scripts" / "YOLO" / "YOLO_Summary_Of_Results_V2.ipynb",
          *[B / f for f in ("bench_config.py", "report.py", "load_test.py", "visualize.py", "onnx_benchmark.py",
                            "README.md", "notebooks_src/build_notebooks.py", "NB04_Test_obciazenia.ipynb",
                            "NB06_Ilustracje.ipynb")],
          Path(__file__), p.YOLO_DIR / "run_pipeline_V2.py"]
pushed = p.commit_push(
    "Benchmarki ChokePoint dla modeli V2: jakość systemu (NB02), komponenty (NB03), podsumowanie V2",
    """- NB02: results/2026-12-15_2123 – 4 modele bazowe V2 i 4 po fine-tuningu dzień + noc, SFace, p1 i p2, 3 przebiegi
  (tabele, raporty i wykresy; bez surowych danych)
- NB03: results/komponenty_2026-12-14_1104 – YOLO, modele twarzy i wpływ wycięcia (raporty, tabele, wykresy)
- podsumowanie modeli dziennych V2: YOLO_Summary_Of_Results_V2 i models/YOLO/comperason_V2
- benchmark jak aplikacja: jeden model na całą dobę (APP_YOLO = najnowszy yolo26m-night) w NB04, NB06,
  load_test i visualize; raport NB02 porównuje z tym modelem; eksport ONNX w NB05 rozróżnia wersje wag""",
    normal, force)
p.status(f"KONIEC po NB02 (push: {'OK' if pushed else 'NIEUDANY'}); wyłączam komputer")
p.shutdown_windows(pushed)
