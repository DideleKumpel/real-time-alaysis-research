"""Metryki, wykresy i raport testu obciążenia (load_test.py)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import bench_config as cfg
import metrics as M
import report as R
from report import COND_LABEL, GRID, INK, INK2, SERIES, SURFACE, plt

KEYS = ["condition", "yolo", "face_model", "cameras"]
ENGINE_LABEL = {"pytorch": "PyTorch + OpenCV (jak w aplikacji)", "onnx-gpu": "ONNX Runtime na GPU (YOLO i SFace)"}
ENGINE_SHORT = {"pytorch": "PyTorch", "onnx-gpu": "ONNX GPU"}


def _read(raw: Path, kind: str) -> pd.DataFrame:
    files = sorted(raw.glob(f"{kind}_*.csv"))
    return pd.concat([pd.read_csv(f, dtype={"person_id": str}) for f in files], ignore_index=True) if files else pd.DataFrame()


def load_metrics(raw: Path, max_fps: float) -> pd.DataFrame:
    frames, cap, ev, sysm = (_read(raw, k) for k in ("frames", "capture", "events", "system"))
    rows = []
    for key, g in frames.groupby(KEYS + ["run"]):
        k = dict(zip(KEYS + ["run"], key))
        c = cap[(cap[list(k)] == pd.Series(k)).all(axis=1)]
        s = sysm[(sysm[list(k)] == pd.Series(k)).all(axis=1)] if not sysm.empty else pd.DataFrame()
        e = ev[(ev[list(k)] == pd.Series(k)).all(axis=1)] if not ev.empty else pd.DataFrame()
        per_cam_fps = c["analyzed"] / c["duration_s"]
        active = g[g.ai_active == 1]
        row = {
            **k,
            "fps_per_camera": per_cam_fps.mean(),
            "fps_min_camera": per_cam_fps.min(),
            "target_ratio": per_cam_fps.mean() / max_fps,
            "total_fps": per_cam_fps.sum(),
            "skipped_frames": 1 - c["analyzed"].sum() / max(1, c["captured"].sum()),
            "latency_ms": g["latency_ms"].mean(),
            "latency_ms_p95": g["latency_ms"].quantile(0.95),
            "latency_active_ms": active["latency_ms"].mean() if len(active) else np.nan,   # klatki z YOLO
            "staleness_ms_p95": g["staleness_ms"].quantile(0.95),
            "ai_active_share": g["ai_active"].mean(),
            "capture_late": int(c["capture_late"].sum()),
        }
        for col, name in (("cpu_percent", "cpu"), ("rss_mb", "ram_mb"), ("gpu_percent", "gpu"), ("gpu_mem_mb", "gpu_mem_mb")):
            if not s.empty and col in s:
                row[f"{name}_mean"] = s[col].mean()
                row[f"{name}_max"] = s[col].max()
        if not e.empty:
            e = e.assign(first_recognition_s=pd.to_numeric(e["first_recognition_s"], errors="coerce"))
            em = M.event_metrics(e.assign(run=k["run"]))
            if not em.empty:
                for col in ("event_f1", "stranger_alarm_rate", "household_false_alarm_rate",
                            "household_recognized_rate", "time_to_recognition_s"):
                    row[col] = em.iloc[0][col]
        rows.append(row)
    return pd.DataFrame(rows)


def _line_chart(summary: pd.DataFrame, metric: str, ylabel: str, title: str, path: Path,
                scale: float = 1.0, target: float | None = None, ylim0: bool = True):
    if f"{metric}_mean" not in summary:
        return
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    combos = summary[["yolo", "face_model"]].drop_duplicates().values.tolist()
    for i, (y, f) in enumerate(combos):
        for cond, ls, mk in (("day", "-", "o"), ("night", "--", "s")):
            d = summary[(summary.yolo == y) & (summary.face_model == f) & (summary.condition == cond)].sort_values("cameras")
            if d.empty:
                continue
            label = f"{COND_LABEL[cond]}" if len(combos) == 1 else f"{y} + {f} · {COND_LABEL[cond]}"
            color = R.COND_COLOR[cond] if len(combos) == 1 else SERIES[i % len(SERIES)]
            ax.errorbar(d.cameras, d[f"{metric}_mean"] * scale, yerr=d[f"{metric}_std"].fillna(0) * scale,
                        color=color, ls=ls, marker=mk, ms=8, lw=2, mec=SURFACE, mew=1.5, capsize=3, label=label)
    if target is not None:
        ax.axhline(target, color=INK2, lw=1.2, ls=":", label="cel (limit aplikacji)")
    cams = sorted(summary.cameras.unique())
    ax.set_xscale("log", base=2)
    ax.set_xticks(cams, [str(c) for c in cams])
    ax.set_xlabel("liczba kamer jednocześnie")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim0:
        ax.set_ylim(bottom=0)
    ax.legend(fontsize=8)
    R._save(fig, path)


def build_load_report(out_dir: Path) -> Path:
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    max_fps = float(meta.get("max_fps", cfg.ANALYSIS_MAX_FPS))
    runs = load_metrics(out_dir / "raw", max_fps)
    if runs.empty:
        raise RuntimeError("Brak wyników testu obciążenia.")
    summary = M.mean_std(runs, KEYS)
    tables, charts = out_dir / "tables", out_dir / "charts"
    tables.mkdir(exist_ok=True)
    charts.mkdir(exist_ok=True)
    runs.to_csv(tables / "load_runs.csv", index=False)
    summary.to_csv(tables / "load_summary.csv", index=False)

    _line_chart(summary, "fps_per_camera", "kl./s na kamerę", "Tempo analizy na kamerę", charts / "L1_fps_per_camera.png",
                target=max_fps)
    _line_chart(summary, "total_fps", "kl./s łącznie", "Łączna przepustowość serwera", charts / "L2_total_fps.png")
    _line_chart(summary, "latency_ms_p95", "ms", "Czas analizy klatki (p95, z czekaniem na blokadę)", charts / "L3_latency_p95.png")
    _line_chart(summary, "skipped_frames", "% klatek kamery", "Klatki pominięte przez analizę", charts / "L4_skipped.png", scale=100)
    _line_chart(summary, "cpu_mean", "% CPU (cały system)", "Obciążenie procesora", charts / "L5_cpu.png")
    _line_chart(summary, "gpu_mean", "% GPU", "Obciążenie karty graficznej", charts / "L6_gpu.png")
    _line_chart(summary, "event_f1", "F1 [%]", "Jakość alarmów pod obciążeniem", charts / "L7_event_f1.png", scale=100)
    _line_chart(summary, "time_to_recognition_s", "s", "Czas do rozpoznania domownika", charts / "L8_time_to_recognition.png")

    dev = " (tylko CPU)" if meta.get("device") == "cpu" else ""
    lines = [f"# Test obciążenia — wiele kamer na jednym serwerze{dev}", "",
             f"- Data: {meta.get('finished', '')} · sprzęt: {meta.get('hardware', '')}",
             f"- Kamery: {meta['cameras']} · limit analizy: {max_fps:g} kl./s na kamerę (ANALYSIS_MAX_FPS) · "
             f"kamera nadaje {cfg.FPS_DATASET:g} kl./s",
             f"- Przebiegi: {meta['repeats']} · czułość {meta.get('sensitivity')}",
             f"- Silnik: {ENGINE_LABEL[meta.get('engine', 'pytorch')]}", ""]
    for (y, f), d in summary.groupby(["yolo", "face_model"]):
        night = meta.get("night_yolo", {}).get(y)
        lines += [f"## {y} + {f}", "", f"Model YOLO dla klatek nocnych: `{night or y}`"
                  + ("." if night else " (ten sam co w dzień)."), ""]
        for cond in ("day", "night"):
            dc = d[d.condition == cond].sort_values("cameras")
            if dc.empty:
                continue
            cap, ref = full_speed_cap(dc)
            lines += [f"**{COND_LABEL[cond].capitalize()}:** pełne tempo analizy (≥ {FULL_SPEED:.0%} tempa przy "
                      f"{int(dc.cameras.min())} kamerze, czyli ≥ {FULL_SPEED * ref:.1f} kl./s) utrzymane do **{cap} kamer**.", "",
                      "| Kamery | kl./s na kamerę | min. kamera | łącznie kl./s | pominięte [%] | analiza p95 [ms] | CPU [%] | GPU [%] "
                      "| RAM procesu, maks. [MB] | pamięć karty, maks. [MB] | F1 alarmów [%] | czas do rozpoznania [s] |",
                      "|---|---|---|---|---|---|---|---|---|---|---|---|"]

            def v(r, m, pct=False, nd=1):
                mean, std = r.get(f"{m}_mean", np.nan), r.get(f"{m}_std", np.nan)
                return R._fmt(mean, std, pct=pct, nd=nd)

            for _, r in dc.iterrows():
                lines.append(f"| {int(r.cameras)} | {v(r, 'fps_per_camera')} | {v(r, 'fps_min_camera')} | {v(r, 'total_fps')} | "
                             f"{v(r, 'skipped_frames', pct=True)} | {v(r, 'latency_ms_p95', nd=0)} | {v(r, 'cpu_mean', nd=0)} | "
                             f"{v(r, 'gpu_mean', nd=0)} | {v(r, 'ram_mb_max', nd=0)} | {v(r, 'gpu_mem_mb_max', nd=0)} | "
                             f"{v(r, 'event_f1', pct=True)} | {v(r, 'time_to_recognition_s', nd=2)} |")
            lines.append("")
    late = int(runs["capture_late"].sum())
    if late:
        lines += [f"> Uwaga: symulator nie zdążył odczytać z dysku {late} klatek (wolny dysk). To nie jest wina pipeline'u, "
                  "ale wyniki mogą być lekko zaniżone.", ""]
    lines += ["## Wykresy", ""] + [f"![{p.stem}](charts/{p.name})" for p in sorted(charts.glob("L*.png"))]
    lines += ["", "## Jak czytać", "",
              "- **kl./s na kamerę** — ile klatek na sekundę faktycznie przeanalizowano dla jednej kamery. Aplikacja ogranicza to do "
              f"{max_fps:g}; spadek poniżej oznacza, że serwer nie nadąża.",
              "- **pominięte** — klatki z kamery, których analiza nie zdążyła wziąć (bierze zawsze najnowszą). Przy 30 kl./s "
              f"i limicie {max_fps:g} kl./s minimum to ok. {100 * (1 - max_fps / cfg.FPS_DATASET):.0f}%.",
              "- **analiza p95** — czas wywołania `MonitoringPipeline.analyze`, łącznie z czekaniem na wspólną blokadę YOLO/DeepFace.",
              "- **F1 alarmów** — jak w benchmarku jakości, ale tylko z klatek, które serwer zdążył przeanalizować. Pokazuje, "
              "czy przy wielu kamerach system nadal poprawnie rozpoznaje domowników i obcych.",
              f"- **pełne tempo** — tempo na kamerę wynosi co najmniej {FULL_SPEED:.0%} tempa zmierzonego przy 1 kamerze. "
              f"Ogranicznik aplikacji daje przy 1 kamerze ok. 9 kl./s (nie {max_fps:g}), więc to on jest punktem odniesienia.",
              "- **RAM procesu** — pamięć całego procesu testu (wszystkie kamery, modele YOLO i SFace, bufory klatek), "
              "czyli tyle, ile zajmowałby serwer aplikacji. **Pamięć karty** dotyczy całej karty, łącznie z innymi programami.", ""]
    path = out_dir / "LOAD_RAPORT.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


FULL_SPEED = 0.95   # „pełne tempo” = co najmniej 95% tempa na kamerę zmierzonego przy 1 kamerze


def full_speed_cap(dc: pd.DataFrame) -> tuple[int, float]:
    """Największa liczba kamer z tempem na kamerę ≥ FULL_SPEED × tempo przy najmniejszej liczbie kamer.

    Odniesieniem jest pomiar przy 1 kamerze, a nie sam limit aplikacji: ogranicznik tempa daje ok. 9 kl./s
    zamiast 10, więc próg „90% z 10 kl./s” przechodził albo nie przez różnice rzędu 0,01 kl./s.
    """
    dc = dc.sort_values("cameras")
    ref = float(dc.fps_per_camera_mean.iloc[0])
    ok = dc[dc.fps_per_camera_mean >= FULL_SPEED * ref]
    return (int(ok.cameras.max()) if not ok.empty else 0), ref


COMPARISON = [   # (metryka, etykieta, skala, miejsca po przecinku)
    ("fps_per_camera", "kl./s na kamerę", 1, 1), ("fps_min_camera", "kl./s najwolniejszej kamery", 1, 1),
    ("latency_active_ms", "analiza klatki z YOLO, średnia [ms]", 1, 1),
    ("latency_ms_p95", "analiza p95 [ms]", 1, 0), ("cpu_mean", "CPU [%]", 1, 0), ("gpu_mean", "GPU [%]", 1, 0),
    ("ram_mb_max", "RAM procesu, maks. [MB]", 1, 0), ("gpu_mem_mb_max", "zajęta pamięć całej karty, maks. [MB]", 1, 0),
    ("event_f1", "F1 alarmów [%]", 100, 1),
]


def build_engine_comparison(base_dir: Path, onnx_dir: Path) -> Path:
    """Porównanie części 1 (PyTorch) i części 2 (ONNX na GPU); zapisywane w folderze części 2."""
    metas = {d: json.loads((d / "meta.json").read_text(encoding="utf-8")) for d in (base_dir, onnx_dir)}
    max_fps = float(metas[onnx_dir].get("max_fps", cfg.ANALYSIS_MAX_FPS))
    parts = []
    for folder in (base_dir, onnx_dir):      # liczone z danych surowych, więc folder części 1 się nie zmienia
        runs = load_metrics(folder / "raw", max_fps)
        parts.append(M.mean_std(runs, KEYS).assign(engine=metas[folder].get("engine", "pytorch")))
    both = pd.concat(parts, ignore_index=True)
    tables, charts = onnx_dir / "tables", onnx_dir / "charts"
    tables.mkdir(exist_ok=True)
    charts.mkdir(exist_ok=True)
    both.to_csv(tables / "engine_comparison.csv", index=False)
    metrics = [m for m in COMPARISON if f"{m[0]}_mean" in both and both[f"{m[0]}_mean"].notna().any()]

    lines = ["# Test obciążenia: PyTorch vs ONNX na GPU", "",
             f"- Część 1 (PyTorch): `{base_dir.name}` · część 2 (ONNX na GPU): `{onnx_dir.name}`",
             "- Te same nagrania, ustawienia, modele i losowania domowników. Wartości w komórkach: **PyTorch → ONNX** (średnie z przebiegów).",
             f"- „Maks. kamer” = największa zmierzona liczba kamer, przy której tempo na kamerę wynosi co najmniej {FULL_SPEED:.0%} "
             "tempa przy 1 kamerze (osobno dla każdego silnika).", ""]
    for (yolo, face), combo in both.groupby(["yolo", "face_model"]):
        lines += [f"## {yolo} + {face}", ""]
        for cond in ("day", "night"):
            d = combo[combo.condition == cond]
            if d.empty:
                continue
            base, onnx = (d[d.engine == e].set_index("cameras") for e in ("pytorch", "onnx-gpu"))
            cams = sorted(base.index.intersection(onnx.index))
            if not cams:
                continue
            best = [full_speed_cap(t.loc[cams].reset_index())[0] for t in (base, onnx)]
            lines += [f"**{COND_LABEL[cond].capitalize()}** — maks. kamer: {best[0]} → {best[1]}", "",
                      "| Kamery | " + " | ".join(label for _, label, _, _ in metrics) + " |", "|" + "---|" * (len(metrics) + 1)]
            for c in cams:
                cells = []
                for m, _, scale, nd in metrics:
                    a, b = (t.at[c, f"{m}_mean"] * scale for t in (base, onnx))
                    cells.append(" → ".join("–" if pd.isna(v) else f"{v:.{nd}f}" for v in (a, b)))
                lines.append(f"| {c} | " + " | ".join(cells) + " |")
            lines.append("")

    panels = [("fps_per_camera", "kl./s na kamerę"), ("latency_ms_p95", "analiza p95 [ms]"),
              ("cpu_mean", "CPU [%]"), ("gpu_mean", "GPU [%]")]
    panels = [p for p in panels if f"{p[0]}_mean" in both and both[f"{p[0]}_mean"].notna().any()]
    for k, ((yolo, face), combo) in enumerate(both.groupby(["yolo", "face_model"])):
        conds = [c for c in ("day", "night") if (combo.condition == c).any()]
        fig, axes = plt.subplots(len(conds), len(panels), figsize=(4.2 * len(panels), 3.4 * len(conds)), squeeze=False)
        for row, cond in zip(axes, conds):
            for ax, (m, label) in zip(row, panels):
                for color, engine in zip(SERIES, ("pytorch", "onnx-gpu")):
                    d = combo[(combo.condition == cond) & (combo.engine == engine)].sort_values("cameras")
                    ax.errorbar(d.cameras, d[f"{m}_mean"], yerr=d[f"{m}_std"].fillna(0), color=color, marker="o", lw=2,
                                capsize=3, label=ENGINE_SHORT[engine])
                if m == "fps_per_camera":
                    ax.axhline(max_fps, color=INK2, lw=1.2, ls=":", label="limit aplikacji")
                    ax.legend(fontsize=8, loc="lower left")
                cams = sorted(combo.cameras.unique())
                ax.set_xscale("log", base=2)
                ax.set_xticks(cams, [str(c) for c in cams])
                ax.set_ylim(bottom=0)
                ax.set_title(f"{label} — {COND_LABEL[cond]}", fontsize=10)
                ax.set_xlabel("liczba kamer")
        name = f"P{k + 1}_pytorch_vs_onnx_gpu.png"
        R._save(fig, charts / name)
        lines += [f"![{yolo} + {face}](charts/{name})", ""]

    lines += ["## Jak czytać", "",
              "- **PyTorch**: wersja z aplikacji. YOLO działa na karcie, a SFace przez OpenCV na procesorze.",
              "- **ONNX GPU**: wszystkie operacje YOLO i SFace działają na karcie (CUDA), bez przejścia na procesor. "
              "Odczyt klatek, detekcja ruchu, skalowanie obrazu i wycinanie twarzy nadal wykonuje procesor.",
              "- Przy małej liczbie kamer tempo w obu wersjach ogranicza limit aplikacji, więc porównuj też czas analizy i obciążenie.",
              "- CPU, GPU i pamięć karty dotyczą całego komputera, więc inne otwarte programy i notatniki też je zwiększają.",
              "- Oba silniki YOLO dostają obraz w tym samym rozmiarze. Małe różnice F1 mogą wynikać z tego, że pod obciążeniem "
              "analizowane są inne klatki.", ""]
    path = onnx_dir / "POROWNANIE_PYTORCH_ONNX.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


if __name__ == "__main__":
    import sys
    print(build_load_report(Path(sys.argv[1])))
