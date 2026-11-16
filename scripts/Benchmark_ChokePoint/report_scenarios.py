"""Raport testu „oświetlenie” (run_scenarios.py): te same metryki co główny benchmark,
ale porównane między wieloma warunkami (wnętrze, słońce, pod słońce, pochmurno, zmierzch, noc)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import metrics as M  # noqa: E402
import report as R  # noqa: E402  (styl wykresów, heatmapa, _fmt)
from lighting import ALL_CONDITIONS, CONDITION_LABELS  # noqa: E402

# Kolor idzie za warunkami (stała kolejność), etykiety po polsku.
COND_COLOR = {c: R.SERIES[i % len(R.SERIES)] for i, c in enumerate(ALL_CONDITIONS)}
R.COND_LABEL.update(CONDITION_LABELS)
R.COND_COLOR.update(COND_COLOR)


def _conds(df: pd.DataFrame) -> list[str]:
    present = set(df["condition"].unique())
    return [c for c in ALL_CONDITIONS if c in present]


def grouped_bars(df: pd.DataFrame, metric: str, ylabel: str, title: str, path: Path, by: str = "yolo",
                 facet: str | None = None, pct: bool = True):
    conds = _conds(df)
    facets = [None] if facet is None else sorted(df[facet].unique())
    cats = sorted(df[by].unique())
    fig, axes = plt.subplots(len(facets), 1, figsize=(max(9, 1.4 * len(cats) + 4), 3.4 * len(facets)), squeeze=False)
    x = np.arange(len(cats))
    width = 0.85 / max(1, len(conds))
    scale = 100 if pct else 1
    for ax, fv in zip(axes[:, 0], facets):
        d = df if fv is None else df[df[facet] == fv]
        for k, cond in enumerate(conds):
            dc = d[d.condition == cond].set_index(by).reindex(cats)
            ax.bar(x + (k - (len(conds) - 1) / 2) * width, dc[f"{metric}_mean"] * scale, width * 0.92,
                   yerr=dc[f"{metric}_std"].fillna(0) * scale, capsize=2, color=COND_COLOR[cond],
                   label=CONDITION_LABELS[cond], error_kw={"ecolor": R.INK2, "elinewidth": 0.8})
        ax.set_xticks(x, cats, rotation=20, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title if fv is None else f"{title} — {fv}")
        if pct:
            ax.set_ylim(0, 105)
        ax.legend(loc="upper left", ncol=3, fontsize=8)
    R._save(fig, path)


def condition_heatmap(combo: pd.DataFrame, metric: str, title: str, path: Path, delta: bool = False):
    """Wiersze = kombinacja YOLO + model twarzy, kolumny = warunki. delta=True: różnica względem wnętrza."""
    conds = _conds(combo)
    combo = combo.assign(label=combo.yolo + " + " + combo.face_model)
    piv = combo.pivot(index="label", columns="condition", values=f"{metric}_mean").reindex(columns=conds) * 100
    if delta:
        if "day" not in piv.columns:
            return
        piv = piv.sub(piv["day"], axis=0).drop(columns="day")
    piv = piv.sort_values(piv.columns[0], ascending=False) if not piv.empty else piv
    if piv.empty:
        return
    fig, ax = plt.subplots(figsize=(1.7 * len(piv.columns) + 3.5, 0.42 * len(piv) + 1.8))
    ax.grid(False)
    vals = piv.to_numpy(dtype=float)
    if delta:
        lim = max(1.0, np.nanmax(np.abs(vals)))
        im = ax.imshow(vals, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
    else:
        im = ax.imshow(vals, cmap=R.BLUE_RAMP, vmin=0, vmax=100, aspect="auto")
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            if np.isnan(v):
                continue
            dark = (abs(v) > 0.6 * lim) if delta else v > 60
            ax.text(j, i, f"{v:+.1f}" if delta else f"{v:.1f}", ha="center", va="center", fontsize=8.5,
                    color="white" if dark else R.INK)
    ax.set_xticks(range(len(piv.columns)), [CONDITION_LABELS[c].replace(" (symulacja)", "*") for c in piv.columns],
                  rotation=20, ha="right")
    ax.set_yticks(range(len(piv)), piv.index)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    R._save(fig, path)


def markdown(res: dict, out_dir: Path, meta: dict) -> str:
    combo, det = res["combo_summary"], res["detection_summary"]
    conds = _conds(combo)
    lines = ["# Test warunków oświetlenia — ChokePoint portal 2 (wejście)", "",
             f"- Data: {meta.get('finished', '')}",
             f"- Sekwencje: {', '.join(meta.get('sequences', []))}",
             f"- Rejestracja domowników: sesja {', '.join(meta.get('enroll_sessions', []))} (zawsze oryginalne klatki, "
             f"bo zdjęcia domowników robi się telefonem w dobrym świetle)",
             f"- Testy: sesje {', '.join(meta.get('probe_sessions', []))} w każdym z warunków",
             f"- Przebiegi: {meta.get('repeats')} (ziarna: {meta.get('seeds')}) · krok klatek: {meta.get('frame_step')} · "
             f"czułość: {meta.get('sensitivity')}",
             f"- Sprzęt: {meta.get('hardware', '')}", "",
             "> ChokePoint jest nagrany w budynku. „Wnętrze” to oryginalne klatki, warunki zewnętrzne i noc są "
             "symulowane na tych samych klatkach (`lighting.py`, `night.py`), więc różnice wynikają tylko z oświetlenia.", "",
             "## Podsumowanie: F1 alarmów w każdych warunkach [%]", "",
             "| YOLO | Model twarzy | " + " | ".join(CONDITION_LABELS[c] for c in conds) + " |",
             "|---|---|" + "---|" * len(conds)]
    order = combo[combo.condition == conds[0]].sort_values("event_f1_mean", ascending=False)[["yolo", "face_model"]]
    for _, k in order.iterrows():
        cells = []
        for c in conds:
            r = combo[(combo.condition == c) & (combo.yolo == k.yolo) & (combo.face_model == k.face_model)]
            cells.append(R._fmt(r.event_f1_mean.iloc[0], r.event_f1_std.iloc[0]) if len(r) else "–")
        lines.append(f"| {k.yolo} | {k.face_model} | " + " | ".join(cells) + " |")
    lines.append("")

    for c in conds:
        d = combo[combo.condition == c].sort_values(["event_f1_mean", "pipeline_fps_mean"], ascending=False)
        lines += [f"## {CONDITION_LABELS[c].capitalize()}", "",
                  "| # | YOLO | Model twarzy | F1 alarmów [%] | Obcy wykryci [%] | Fałszywe alarmy [%] | TAR klatek [%] | FAR klatek [%] | Nieczytelne [%] | EER [%] | FPS |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for i, (_, r) in enumerate(d.iterrows(), 1):
            lines.append(
                f"| {i} | {r.yolo} | {r.face_model} | {R._fmt(r.event_f1_mean, r.event_f1_std)} | "
                f"{R._fmt(r.stranger_alarm_rate_mean, r.stranger_alarm_rate_std)} | "
                f"{R._fmt(r.household_false_alarm_rate_mean, r.household_false_alarm_rate_std)} | "
                f"{R._fmt(r.tar_end_to_end_mean, r.tar_end_to_end_std)} | {R._fmt(r.far_readable_mean, r.far_readable_std)} | "
                f"{R._fmt(r.unreadable_rate_mean, r.unreadable_rate_std)} | {R._fmt(r.eer_mean, r.eer_std)} | "
                f"{R._fmt(r.pipeline_fps_mean, r.pipeline_fps_std, pct=False)} |")
        lines.append("")

    lines += ["## Detekcja (YOLO) w każdych warunkach", "",
              "| Warunki | YOLO | Recall głowy [%] | Recall osoby [%] | Głowa czytelna ≥60 px [%] | Fałszywe głowy / kl. | ms / kl. |",
              "|---|---|---|---|---|---|---|"]
    for c in conds:
        for _, r in det[det.condition == c].sort_values("head_recall_mean", ascending=False).iterrows():
            lines.append(f"| {CONDITION_LABELS[c]} | {r.yolo} | {R._fmt(r.head_recall_mean, r.head_recall_std)} | "
                         f"{R._fmt(r.person_recall_mean, r.person_recall_std)} | {R._fmt(r.readable_rate_mean, r.readable_rate_std)} | "
                         f"{R._fmt(r.false_heads_per_frame_mean, r.false_heads_per_frame_std, pct=False, nd=3)} | "
                         f"{R._fmt(r.yolo_ms_mean, r.yolo_ms_std, pct=False)} |")
    lines += ["", "## Wykresy", ""]
    for png in sorted((out_dir / "charts").glob("*.*")):
        if png.suffix.lower() in (".png", ".jpg"):
            lines.append(f"![{png.stem}](charts/{png.name})")
    lines += ["", "Metryki są liczone tak samo jak w głównym benchmarku (`metrics.py`) — słownik w jego `RAPORT.md`.", ""]
    return "\n".join(lines)


def build_lighting_report(out_dir: Path, meta: dict | None = None) -> Path:
    meta = meta or {}
    if (out_dir / "meta.json").exists():
        meta = {**json.loads((out_dir / "meta.json").read_text(encoding="utf-8")), **meta}
    res = M.compute_all(out_dir / "raw")
    tables, charts = out_dir / "tables", out_dir / "charts"
    tables.mkdir(exist_ok=True)
    charts.mkdir(exist_ok=True)
    for name in ("detection_runs", "combo_runs", "detection_summary", "combo_summary"):
        res[name].to_csv(tables / f"{name}.csv", index=False, encoding="utf-8")

    combo, det = res["combo_summary"], res["detection_summary"]
    condition_heatmap(combo, "event_f1", "F1 alarmów [%] w różnych warunkach (* = symulacja)", charts / "01_f1_warunki.png")
    condition_heatmap(combo, "event_f1", "Zmiana F1 alarmów względem wnętrza [pp]", charts / "02_f1_zmiana_vs_wnetrze.png", delta=True)
    condition_heatmap(combo, "tar_end_to_end", "Domownik rozpoznany (klatki) [%]", charts / "03_tar_warunki.png")
    condition_heatmap(combo, "household_false_alarm_rate", "Fałszywe alarmy u domowników [%]", charts / "04_falszywe_alarmy_warunki.png")
    grouped_bars(det, "head_recall", "recall [%]", "Wykrycie głowy (YOLO) w różnych warunkach", charts / "05_head_recall.png")
    grouped_bars(det, "readable_rate", "[%]", "Głowa wykryta i ≥ 60 px", charts / "06_readable_rate.png")
    grouped_bars(combo, "event_f1", "F1 [%]", "F1 alarmów", charts / "07_f1_slupki.png", facet="face_model")
    preview = out_dir / "podglad_warunkow.jpg"
    if preview.exists():
        (charts / "00_podglad_warunkow.jpg").write_bytes(preview.read_bytes())

    report = out_dir / "RAPORT.md"
    report.write_text(markdown(res, out_dir, meta), encoding="utf-8")
    return report
