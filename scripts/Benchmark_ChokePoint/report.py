"""Wykresy i raport Markdown z wyników benchmarku."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

import metrics as M  # noqa: E402

# Paleta (kolejność stała — kolor idzie za kategorią, nie za pozycją)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
COND_COLOR = {"day": SERIES[0], "night": SERIES[6]}
COND_LABEL = {"day": "dzień", "night": "noc (symulacja)"}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE_RAMP = LinearSegmentedColormap.from_list(
    "blue", ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
MARKERS = ["o", "s", "^", "D", "v", "P"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": INK, "legend.frameon": False,
})


def _save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _yolo_order(summary: pd.DataFrame) -> list[str]:
    return sorted(summary["yolo"].unique())


# --------------------------------------------------------------------------------------------
def heatmap(combo: pd.DataFrame, metric: str, condition: str, title: str, path: Path, pct: bool = True):
    d = combo[combo.condition == condition]
    if d.empty:
        return
    yolos = _yolo_order(combo)
    fms = sorted(d.face_model.unique())
    mean = d.pivot(index="yolo", columns="face_model", values=f"{metric}_mean").reindex(index=yolos, columns=fms)
    std = d.pivot(index="yolo", columns="face_model", values=f"{metric}_std").reindex(index=yolos, columns=fms)
    fig, ax = plt.subplots(figsize=(1.6 * len(fms) + 3, 0.55 * len(yolos) + 1.6))
    ax.grid(False)
    scale = 100 if pct else 1
    im = ax.imshow(mean.to_numpy(dtype=float) * scale, cmap=BLUE_RAMP, vmin=0, vmax=100 if pct else None, aspect="auto")
    for i in range(len(yolos)):
        for j in range(len(fms)):
            m, s = mean.iat[i, j], std.iat[i, j]
            if pd.isna(m):
                continue
            txt = f"{m*100:.1f}±{(0 if pd.isna(s) else s)*100:.1f}" if pct else f"{m:.2f}±{(0 if pd.isna(s) else s):.2f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.5,
                    color="white" if (m if pct else 0) > 0.6 else INK)
    ax.set_xticks(range(len(fms)), fms)
    ax.set_yticks(range(len(yolos)), yolos)
    ax.set_title(f"{title} — {COND_LABEL[condition]}")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    _save(fig, path)


def paired_bars(df: pd.DataFrame, metric: str, ylabel: str, title: str, path: Path, by: str = "yolo",
                facet: str | None = None, pct: bool = True):
    facets = [None] if facet is None else sorted(df[facet].unique())
    fig, axes = plt.subplots(len(facets), 1, figsize=(max(8, 0.9 * df[by].nunique() + 3), 3.2 * len(facets)),
                             squeeze=False)
    cats = sorted(df[by].unique())
    x = np.arange(len(cats))
    width = 0.38
    for ax, fv in zip(axes[:, 0], facets):
        d = df if fv is None else df[df[facet] == fv]
        for k, cond in enumerate(["day", "night"]):
            dc = d[d.condition == cond].set_index(by).reindex(cats)
            if dc[f"{metric}_mean"].isna().all():
                continue
            scale = 100 if pct else 1
            ax.bar(x + (k - 0.5) * width, dc[f"{metric}_mean"] * scale, width * 0.92,
                   yerr=dc[f"{metric}_std"].fillna(0) * scale, capsize=3, color=COND_COLOR[cond],
                   label=COND_LABEL[cond], error_kw={"ecolor": INK2, "elinewidth": 1})
        ax.set_xticks(x, cats, rotation=20, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title if fv is None else f"{title} — {fv}")
        if pct:
            ax.set_ylim(0, 105)
        ax.legend(loc="upper left", ncol=2)
    _save(fig, path)


def scatter_quality_speed(combo: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    fms = sorted(combo.face_model.unique())
    for cond in ["day", "night"]:
        for i, fm in enumerate(fms):
            d = combo[(combo.condition == cond) & (combo.face_model == fm)]
            if d.empty:
                continue
            ax.errorbar(d["pipeline_fps_mean"], d["event_f1_mean"] * 100, xerr=d["pipeline_fps_std"].fillna(0),
                        yerr=d["event_f1_std"].fillna(0) * 100, fmt=MARKERS[i % len(MARKERS)], ms=8,
                        color=COND_COLOR[cond], mec=SURFACE, mew=1.5, ecolor=GRID, elinewidth=1,
                        label=f"{fm} · {COND_LABEL[cond]}")
    best = combo.sort_values("event_f1_mean", ascending=False).groupby("condition").head(1)
    for _, r in best.iterrows():
        ax.annotate(f"{r.yolo} + {r.face_model}", (r.pipeline_fps_mean, r.event_f1_mean * 100),
                    xytext=(8, 6), textcoords="offset points", fontsize=8.5, color=INK)
    ax.set_xlabel("FPS całego pipeline'u (YOLO + DeepFace) — więcej = szybciej")
    ax.set_ylabel("F1 alarmów dla przejść osób [%]")
    ax.set_title("Jakość vs szybkość — każda kombinacja YOLO × model twarzy")
    ax.legend(loc="lower right", fontsize=8, ncol=2)
    _save(fig, path)


def roc_curves(faces: pd.DataFrame, yolo_by_cond: dict[str, str], path: Path):
    """yolo_by_cond: model YOLO osobno dla dnia i nocy (w nocy najlepszy jest zwykle model po fine-tuningu)."""
    fms = sorted(faces.face_model.unique())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, cond in zip(axes, ["day", "night"]):
        yolo = yolo_by_cond.get(cond)
        for i, fm in enumerate(fms):
            g = faces[(faces.condition == cond) & (faces.yolo == yolo) & (faces.face_model == fm)]
            if g.empty:
                continue
            dir_, far = M.open_set_curve(g[g.household == 1], g[g.household == 0])
            o = np.argsort(far)
            ax.plot(far[o] * 100, dir_[o] * 100, lw=2, color=SERIES[i % len(SERIES)], label=fm)
            thr = g["threshold"].iloc[0]
            k = int(np.argmin(np.abs(M.THRESHOLDS - thr)))
            ax.plot(far[k] * 100, dir_[k] * 100, "o", ms=8, color=SERIES[i % len(SERIES)], mec=SURFACE, mew=1.5)
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Obcy uznani za domownika — FAR [%] (skala log.)")
        ax.set_title(f"ROC zbioru otwartego — {COND_LABEL[cond]}" + (f" (YOLO: {yolo})" if yolo else ""))
    axes[0].set_ylabel("Domownik poprawnie rozpoznany — DIR [%]")
    axes[0].legend(loc="lower right")
    fig.suptitle("Najlepszy YOLO w danych warunkach · kropka = próg używany w aplikacji", color=INK2, fontsize=9)
    _save(fig, path)


def distance_hist(faces: pd.DataFrame, yolo_by_cond: dict[str, str], path: Path):
    fms = sorted(faces.face_model.unique())
    fig, axes = plt.subplots(len(fms), 2, figsize=(12, 2.8 * len(fms)), squeeze=False)
    bins = np.linspace(0, 1.4, 57)
    for r, fm in enumerate(fms):
        for c, cond in enumerate(["day", "night"]):
            ax = axes[r, c]
            yolo = yolo_by_cond.get(cond)
            g = faces[(faces.condition == cond) & (faces.yolo == yolo) & (faces.face_model == fm)]
            g = g[g.raw_distance.notna()]
            if g.empty:
                continue
            hh = g[(g.household == 1) & (g.raw_name.astype(str) == g.person_id.astype(str))]
            st = g[g.household == 0]
            ax.hist(hh.raw_distance.astype(float), bins=bins, alpha=0.75, color=SERIES[0], label="domownik (właściwa osoba)")
            ax.hist(st.raw_distance.astype(float), bins=bins, alpha=0.75, color=SERIES[1], label="obcy (najbliższy domownik)")
            ax.axvline(g["threshold"].iloc[0], color=INK, lw=1.5, ls="--", label="próg aplikacji")
            ax.set_title(f"{fm} — {COND_LABEL[cond]} (YOLO: {yolo})")
            ax.set_xlabel("odległość kosinusowa")
            if r == 0 and c == 0:
                ax.legend(fontsize=8)
    fig.suptitle("Rozkład odległości (najlepszy YOLO w danych warunkach)", color=INK2, fontsize=9)
    _save(fig, path)


def degradation(combo: pd.DataFrame, path: Path):
    day = combo[combo.condition == "day"].set_index(["yolo", "face_model"])
    night = combo[combo.condition == "night"].set_index(["yolo", "face_model"])
    common = day.index.intersection(night.index)
    if common.empty:
        return
    drop = (day.loc[common, "event_f1_mean"] - night.loc[common, "event_f1_mean"]) * 100
    drop = drop.sort_values()
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(drop) + 1.5))
    labels = [f"{y} + {f}" for y, f in drop.index]
    ax.barh(labels, drop.values, color=SERIES[6], height=0.7)
    ax.set_xlabel("Spadek F1 alarmów: dzień − noc [punkty procentowe] (mniej = odporniejsza kombinacja)")
    ax.set_title("Odporność na warunki nocne")
    ax.grid(axis="y", visible=False)
    _save(fig, path)


# --------------------------------------------------------------------------------------------
def _fmt(m, s, pct=True, nd=1):
    if pd.isna(m):
        return "–"
    s = 0 if pd.isna(s) else s
    return f"{m*100:.{nd}f} ± {s*100:.{nd}f}" if pct else f"{m:.{nd}f} ± {s:.{nd}f}"


NIGHT_TABLE_METRICS = [   # (kolumna, etykieta, czy procent)
    ("head_recall", "Recall głowy", True), ("readable_rate", "Głowa czytelna", True),
    ("false_heads_per_frame", "Fałszywe głowy / kl.", False),
    ("event_f1", "F1 alarmów", True), ("tar_end_to_end", "TAR klatek", True),
]


def night_finetune_table(df: pd.DataFrame, csv_path: Path, extra: tuple[str, ...] = ()) -> list[str]:
    """Tabela „model bazowy → wersja -night” (dzień i noc) dla par obecnych w wynikach; zapisuje też CSV.

    `df`: zestawienie z kolumnami yolo, condition (+ `extra`, np. face_model) i <metryka>_mean.
    """
    import bench_config as cfg

    metrics = [m for m in NIGHT_TABLE_METRICS if f"{m[0]}_mean" in df]
    keys = ["yolo", "condition", *extra]
    by_key = {tuple(r[k] for k in keys): r for r in df.to_dict("records")}
    rows = []
    for key, base in by_key.items():
        night = cfg.night_counterpart(key[0])
        tuned = by_key.get((night, *key[1:]))
        if night is None or tuned is None:
            continue
        row = {**dict(zip(keys, key)), "yolo_night": night}
        for m, _, _ in metrics:
            a, b = base[f"{m}_mean"], tuned[f"{m}_mean"]
            row.update({f"{m}_base": a, f"{m}_tuned": b, f"{m}_delta": b - a})
        rows.append(row)
    if not rows:
        return []
    table = pd.DataFrame(rows).sort_values(["condition", *extra, "yolo"])
    table.to_csv(csv_path, index=False, encoding="utf-8")

    def cell(r, m, pct):
        a, b, d = r[f"{m}_base"], r[f"{m}_tuned"], r[f"{m}_delta"]
        if pd.isna(a) or pd.isna(b):
            return "–"
        return f"{a * 100:.1f} → {b * 100:.1f}% ({d * 100:+.1f} pp)" if pct else f"{a:.3f} → {b:.3f} ({d:+.3f})"

    head = ["Warunki", "Model bazowy → nocny", *(["Model twarzy"] if extra else []), *[lbl for _, lbl, _ in metrics]]
    lines = [f"**Efekt fine-tuningu nocnego — {'cały pipeline' if extra else 'samo YOLO'}** (model bazowy → wersja `-night`, te same klatki):", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in table.iterrows():
        lines.append("| " + " | ".join([COND_LABEL.get(r.condition, r.condition), f"{r.yolo} → {r.yolo_night}",
                                        *[str(r[k]) for k in extra], *[cell(r, m, pct) for m, _, pct in metrics]]) + " |")
    return [*lines, ""]


def markdown_report(res: dict, out_dir: Path, meta: dict) -> str:
    combo = res["combo_summary"]
    det = res["detection_summary"]
    title = "# Benchmark pipeline'u Guardian na zbiorze ChokePoint"
    if meta.get("scenario_label"):
        title += f" — {meta['scenario_label']}"
    lines = [title, ""]
    lines += [f"- Data: {meta.get('finished', '')}",
              f"- Przebiegi: {meta.get('repeats')} (ziarna: {meta.get('seeds')})",
              f"- Sekwencje: {', '.join(meta.get('sequences', []))}",
              f"- Czułość: poziom {meta.get('sensitivity')} · krok klatek: {meta.get('frame_step')} "
              f"(= {30 / max(1, meta.get('frame_step', 1)):.0f} kl./s analizy) · augmentacja: {meta.get('augmentation')}",
              f"- Sprzęt: {meta.get('hardware', '')}", ""]

    for cond in ["day", "night"]:
        d = combo[combo.condition == cond].sort_values(["event_f1_mean", "pipeline_fps_mean"], ascending=False)
        if d.empty:
            continue
        b = d.iloc[0]
        lines += [f"## {COND_LABEL[cond].capitalize()}", "",
                  f"**Najlepsza kombinacja:** `{b.yolo}` + `{b.face_model}` — F1 alarmów {_fmt(b.event_f1_mean, b.event_f1_std)} %, "
                  f"fałszywe alarmy u domowników {_fmt(b.household_false_alarm_rate_mean, b.household_false_alarm_rate_std)} %, "
                  f"wykryci obcy {_fmt(b.stranger_alarm_rate_mean, b.stranger_alarm_rate_std)} %, "
                  f"{b.pipeline_fps_mean:.1f} FPS.", "",
                  "| # | YOLO | Model twarzy | F1 alarmów [%] | Obcy wykryci [%] | Fałszywe alarmy [%] | TAR klatek [%] | FAR klatek [%] | EER [%] | AUC | FPS |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for i, (_, r) in enumerate(d.iterrows(), 1):
            lines.append(
                f"| {i} | {r.yolo} | {r.face_model} | {_fmt(r.event_f1_mean, r.event_f1_std)} | "
                f"{_fmt(r.stranger_alarm_rate_mean, r.stranger_alarm_rate_std)} | "
                f"{_fmt(r.household_false_alarm_rate_mean, r.household_false_alarm_rate_std)} | "
                f"{_fmt(r.tar_end_to_end_mean, r.tar_end_to_end_std)} | {_fmt(r.far_readable_mean, r.far_readable_std)} | "
                f"{_fmt(r.eer_mean, r.eer_std)} | {_fmt(r.auc_mean, r.auc_std, pct=False, nd=3)} | "
                f"{_fmt(r.pipeline_fps_mean, r.pipeline_fps_std, pct=False)} |")
        lines.append("")

    lines += ["## Detekcja (YOLO)", "",
              "| Warunki | YOLO | Recall głowy [%] | Recall osoby [%] | Głowa czytelna ≥60 px [%] | Fałszywe głowy / kl. | Fałszywe detekcje na pustej kl. | ms / kl. |",
              "|---|---|---|---|---|---|---|---|"]
    for _, r in det.sort_values(["condition", "head_recall_mean"], ascending=[True, False]).iterrows():
        lines.append(f"| {COND_LABEL[r.condition]} | {r.yolo} | {_fmt(r.head_recall_mean, r.head_recall_std)} | "
                     f"{_fmt(r.person_recall_mean, r.person_recall_std)} | {_fmt(r.readable_rate_mean, r.readable_rate_std)} | "
                     f"{_fmt(r.false_heads_per_frame_mean, r.false_heads_per_frame_std, pct=False, nd=3)} | "
                     f"{_fmt(r.bg_false_detections_per_frame_mean, r.bg_false_detections_per_frame_std, pct=False, nd=3)} | "
                     f"{_fmt(r.yolo_ms_mean, r.yolo_ms_std, pct=False)} |")
    lines.append("")
    lines += night_finetune_table(det, out_dir / "tables" / "night_finetune_detection.csv")
    lines += night_finetune_table(combo, out_dir / "tables" / "night_finetune_pipeline.csv", ("face_model",))
    lines += ["## Wykresy", ""]
    for png in sorted((out_dir / "charts").glob("*.png")):
        lines.append(f"![{png.stem}](charts/{png.name})")
    lines += ["", "## Słownik metryk", "",
              "- **F1 alarmów** — przejście osoby = zdarzenie; pozytyw = alarm. Obcy z alarmem = TP, domownik z alarmem = FP. "
              "Decyzję podejmuje `IncidentEventTracker` z aplikacji przy wybranej czułości.",
              "- **TAR klatek** — odsetek klatek domownika, na których został poprawnie rozpoznany (od końca do końca, łącznie z niewykrytą głową).",
              "- **FAR klatek** — odsetek czytelnych twarzy obcych uznanych za domownika.",
              "- **EER / AUC** — z krzywej ROC zbioru otwartego (DIR vs FAR) przy zmiennym progu; niezależne od progu aplikacji.",
              "- **FPS** — 1000 / (czas YOLO + czas DeepFace dla wszystkich twarzy na klatce).", ""]
    return "\n".join(lines)


def build_report(out_dir: Path, meta: dict | None = None) -> Path:
    meta = meta or {}
    meta_path = out_dir / "meta.json"
    if meta_path.exists():
        meta = {**json.loads(meta_path.read_text(encoding="utf-8")), **meta}
    res = M.compute_all(out_dir / "raw")
    tables = out_dir / "tables"
    charts = out_dir / "charts"
    tables.mkdir(exist_ok=True)
    charts.mkdir(exist_ok=True)

    for name in ("detection_runs", "combo_runs", "detection_summary", "combo_summary"):
        res[name].to_csv(tables / f"{name}.csv", index=False, encoding="utf-8")
    for cond in ["day", "night"]:
        sub = res["combo_summary"][res["combo_summary"].condition == cond]
        if not sub.empty:
            sub.sort_values("event_f1_mean", ascending=False).to_csv(tables / f"ranking_{cond}.csv", index=False)

    combo, det, faces = res["combo_summary"], res["detection_summary"], res["raw"]["faces"]
    for cond in ["day", "night"]:
        heatmap(combo, "event_f1", cond, "F1 alarmów [%]", charts / f"01_heatmap_f1_{cond}.png")
        heatmap(combo, "tar_end_to_end", cond, "Domownik rozpoznany (klatki) [%]", charts / f"02_heatmap_tar_{cond}.png")
        heatmap(combo, "household_false_alarm_rate", cond, "Fałszywe alarmy u domowników [%]", charts / f"03_heatmap_false_alarms_{cond}.png")
    paired_bars(combo, "event_f1", "F1 [%]", "F1 alarmów: dzień vs noc", charts / "04_f1_day_vs_night.png", facet="face_model")
    paired_bars(det, "head_recall", "recall [%]", "Wykrycie głowy (YOLO)", charts / "05_head_recall.png")
    paired_bars(det, "readable_rate", "[%]", "Głowa wykryta i ≥ 60 px (trafi do DeepFace)", charts / "06_readable_rate.png")
    paired_bars(combo, "pipeline_fps", "FPS", "Szybkość pipeline'u", charts / "07_fps.png", facet="face_model", pct=False)
    scatter_quality_speed(combo, charts / "08_quality_vs_speed.png")
    degradation(combo, charts / "09_night_degradation.png")
    if not faces.empty:
        best = combo.sort_values(["event_f1_mean", "pipeline_fps_mean"], ascending=False).groupby("condition").head(1)
        ref_yolo = dict(zip(best.condition, best.yolo))
        roc_curves(faces, ref_yolo, charts / "10_roc.png")
        distance_hist(faces, ref_yolo, charts / "11_distance_hist.png")

    report = out_dir / "RAPORT.md"
    report.write_text(markdown_report(res, out_dir, meta), encoding="utf-8")
    return report


def build_scenario_comparison(out_dir: Path) -> Path:
    """Zestawienie scenariuszy (p1 / p2 / tłum): najlepsza kombinacja i kombinacja domyślna aplikacji."""
    import bench_config as cfg

    # Domyślny YOLO aplikacji ma w wynikach nazwę desktop/<model> albo <model> (te same wagi). W nocy bierzemy jego
    # wersję -night, jeśli była mierzona (starsze wyniki jej nie mają).
    day_default = cfg.DEFAULT_YOLO.removeprefix("desktop/")
    night_default = cfg.night_counterpart(cfg.DEFAULT_YOLO)
    rows = []
    for sc_dir in sorted(d for d in out_dir.iterdir() if (d / "tables" / "combo_summary.csv").exists()):
        meta = json.loads((sc_dir / "meta.json").read_text(encoding="utf-8"))
        combo = pd.read_csv(sc_dir / "tables" / "combo_summary.csv")
        det = pd.read_csv(sc_dir / "tables" / "detection_summary.csv")
        for cond in ("day", "night"):
            d = combo[combo.condition == cond].sort_values(["event_f1_mean", "pipeline_fps_mean"], ascending=False)
            if d.empty:
                continue
            best = d.iloc[0]
            preferred = ([night_default] if cond == "night" else []) + [cfg.DEFAULT_YOLO, day_default]
            default_yolo = next((y for y in preferred if y in set(d.yolo)), "")
            default = d[(d.yolo == default_yolo) & (d.face_model == cfg.DEFAULT_FACE_MODEL)]
            dd = det[(det.condition == cond) & (det.yolo == best.yolo)]
            rows.append({
                "scenario": meta.get("scenario", sc_dir.name), "label": meta.get("scenario_label", sc_dir.name),
                "condition": cond, "best": f"{best.yolo} + {best.face_model}",
                "best_f1_mean": best.event_f1_mean, "best_f1_std": best.event_f1_std,
                "best_far_mean": best.far_readable_mean, "best_far_std": best.far_readable_std,
                "best_tar_mean": best.tar_end_to_end_mean, "best_tar_std": best.tar_end_to_end_std,
                "head_recall_mean": dd.head_recall_mean.iloc[0] if len(dd) else np.nan,
                "head_recall_std": dd.head_recall_std.iloc[0] if len(dd) else np.nan,
                "default_yolo": default_yolo,
                "default_f1_mean": default.event_f1_mean.iloc[0] if len(default) else np.nan,
                "default_f1_std": default.event_f1_std.iloc[0] if len(default) else np.nan,
            })
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "porownanie_scenariuszy.csv", index=False)

    if not table.empty:
        scen = list(dict.fromkeys(table.scenario))
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
        for ax, (col, title) in zip(axes, (("best_f1", "Najlepsza kombinacja w scenariuszu"),
                                           ("default_f1", f"Domyślny YOLO ({day_default}, w nocy -night, jeśli zmierzony) + {cfg.DEFAULT_FACE_MODEL}"))):
            x = np.arange(len(scen))
            for k, cond in enumerate(("day", "night")):
                d = table[table.condition == cond].set_index("scenario").reindex(scen)
                ax.bar(x + (k - 0.5) * 0.38, d[f"{col}_mean"] * 100, 0.36, yerr=d[f"{col}_std"].fillna(0) * 100,
                       capsize=3, color=COND_COLOR[cond], label=COND_LABEL[cond], error_kw={"ecolor": INK2})
            ax.set_xticks(x, scen)
            ax.set_ylim(0, 105)
            ax.set_title(title, fontsize=10)
            ax.legend(loc="upper right")
        axes[0].set_ylabel("F1 alarmów [%]")
        _save(fig, out_dir / "porownanie_scenariuszy.png")

    lines = ["# Porównanie scenariuszy", "",
             "| Scenariusz | Warunki | Najlepsza kombinacja | F1 alarmów [%] | TAR klatek [%] | FAR klatek [%] | Recall głowy [%] | Domyślny YOLO | F1 domyślnego YOLO [%] |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, r in table.iterrows():
        lines.append(f"| {r.label} | {COND_LABEL[r.condition]} | {r.best} | {_fmt(r.best_f1_mean, r.best_f1_std)} | "
                     f"{_fmt(r.best_tar_mean, r.best_tar_std)} | {_fmt(r.best_far_mean, r.best_far_std)} | "
                     f"{_fmt(r.head_recall_mean, r.head_recall_std)} | {r.default_yolo or '–'} | {_fmt(r.default_f1_mean, r.default_f1_std)} |")
    lines += ["", "![porównanie](porownanie_scenariuszy.png)", "",
              "Szczegóły każdego scenariusza: `<scenariusz>/RAPORT.md`."]
    path = out_dir / "PORÓWNANIE_SCENARIUSZY.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


if __name__ == "__main__":
    import sys

    target = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if target is None:
        from bench_config import RESULTS_DIR
        runs = sorted(p for p in RESULTS_DIR.glob("*") if (p / "raw").exists())
        if not runs:
            sys.exit("Brak wyników w folderze results/.")
        target = runs[-1]
    print(f"Raport: {build_report(target)}")
