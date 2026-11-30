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
             f"- Przebiegi: {meta['repeats']} · czułość {meta.get('sensitivity')}", ""]
    for (y, f), d in summary.groupby(["yolo", "face_model"]):
        night = meta.get("night_yolo", {}).get(y)
        lines += [f"## {y} + {f}", "", f"Model YOLO dla klatek nocnych: `{night or y}`"
                  + ("." if night else " (ten sam co w dzień)."), ""]
        for cond in ("day", "night"):
            dc = d[d.condition == cond].sort_values("cameras")
            if dc.empty:
                continue
            ok = dc[dc.target_ratio_mean >= 0.9]
            cap = int(ok.cameras.max()) if not ok.empty else 0
            lines += [f"**{COND_LABEL[cond].capitalize()}:** pełne tempo analizy (≥ 90% z {max_fps:g} kl./s) utrzymane "
                      f"do **{cap} kamer**." if cap else
                      f"**{COND_LABEL[cond].capitalize()}:** nawet 1 kamera nie osiąga 90% docelowego tempa.", "",
                      "| Kamery | kl./s na kamerę | min. kamera | łącznie kl./s | pominięte [%] | analiza p95 [ms] | CPU [%] | GPU [%] | F1 alarmów [%] | czas do rozpoznania [s] |",
                      "|---|---|---|---|---|---|---|---|---|---|"]

            def v(r, m, pct=False, nd=1):
                mean, std = r.get(f"{m}_mean", np.nan), r.get(f"{m}_std", np.nan)
                return R._fmt(mean, std, pct=pct, nd=nd)

            for _, r in dc.iterrows():
                lines.append(f"| {int(r.cameras)} | {v(r, 'fps_per_camera')} | {v(r, 'fps_min_camera')} | {v(r, 'total_fps')} | "
                             f"{v(r, 'skipped_frames', pct=True)} | {v(r, 'latency_ms_p95', nd=0)} | {v(r, 'cpu_mean', nd=0)} | "
                             f"{v(r, 'gpu_mean', nd=0)} | {v(r, 'event_f1', pct=True)} | {v(r, 'time_to_recognition_s', nd=2)} |")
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
              "czy przy wielu kamerach system nadal poprawnie rozpoznaje domowników i obcych.", ""]
    path = out_dir / "LOAD_RAPORT.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


if __name__ == "__main__":
    import sys
    print(build_load_report(Path(sys.argv[1])))
