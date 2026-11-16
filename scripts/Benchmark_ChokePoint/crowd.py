"""Test „tłum” (run_scenarios.py --test tlum): ChokePoint P2E_S5, gdzie przez bramkę przechodzi
grupa osób naraz, porównany z pojedynczymi przejściami z sesji P2E_S2.

ChokePoint nie ma pozycji oczu dla sesji S5, więc nie da się policzyć TAR/FAR klatka po klatce
(nie wiadomo, kto jest którą głową). Test mierzy to, co da się zmierzyć bez etykiet, w dwóch
wariantach galerii (te same klatki i te same embeddingi, inna galeria):

  mieszany   — zarejestrowanych jest HOUSEHOLD_SIZE losowych osób z P2E_S1, reszta tłumu to obcy:
               system POWINIEN podnieść alarm,
  domownicy  — zarejestrowane są wszystkie osoby z P2E_S1: jeśli tłum składa się z tych samych osób,
               system NIE powinien podnosić alarmu (każdy alarm „obca twarz” to pomyłka, a każda
               „nieznana” twarz to domownik nierozpoznany).

Mierzone: liczba osób i głów na klatce, ile głów jest czytelnych (≥ 60 px), ile odcina limit
MAX_FACES_PER_FRAME, statusy twarzy (domownik / obcy / nieczytelna), konflikty tożsamości
(to samo imię na dwóch głowach w jednej klatce — na pewno błąd), ilu różnych domowników
rozpoznano, alarmy z IncidentEventTracker dla całej sekwencji i czas klatki (FPS) w zależności
od liczby twarzy. Jeżeli w folderze ground truth pojawią się pliki XML dla S5, dodatkowo
liczony jest recall głowy.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import bench_config as cfg
from chokepoint import Sequence
from runner import BenchmarkRunner, RunPlan, TimedYoloDetector, _append_csv, load_frame, select_enroll_candidates

from ai.types import FaceStatus, FrameAnalysis, box_contains_point, compute_verdict, crop_box, group_subjects  # noqa: E402
from app.services.event_tracker import IncidentEventTracker  # noqa: E402

MODES = {
    "mieszany": "tłum z obcymi (alarm oczekiwany)",
    "domownicy": "tłum samych zarejestrowanych osób (alarm niepożądany)",
}
SETS = {"tlum": "tłum (P2E_S5)", "pojedynczo": "pojedyncze przejścia (P2E_S2)"}


@dataclass
class CrowdPlan:
    run: int
    seed: int
    everyone: list[str]                                   # wszyscy z sesji rejestracji
    household: list[str]                                  # wariant „mieszany”
    enroll_candidates: dict
    frames: list[tuple[str, str, list[int]]]              # (zestaw, sekwencja, klatki)


def make_crowd_plan(enroll_seqs: list[Sequence], crowd_seqs: list[Sequence], baseline_seqs: list[Sequence],
                    run: int, seed: int, frame_step: int, household_size: int,
                    max_frames: int | None = None) -> CrowdPlan:
    rng = np.random.default_rng(seed)
    everyone = sorted({f.person_id for s in enroll_seqs for faces in s.gt.values() for f in faces})
    if len(everyone) <= household_size:
        raise RuntimeError(f"Za mało osób w sesji rejestracji ({len(everyone)}).")
    household = sorted(rng.choice(everyone, size=household_size, replace=False).tolist())
    frames: list[tuple[str, str, list[int]]] = []
    for set_name, seqs in (("tlum", crowd_seqs), ("pojedynczo", baseline_seqs)):
        for seq in sorted(seqs, key=lambda s: s.name):
            # tłum: wszystkie klatki (brak etykiet); pojedynczo: klatki, na których ktoś jest
            numbers = sorted(seq.frame_files) if set_name == "tlum" or not seq.gt else sorted(n for n in seq.gt if n in seq.frame_files)
            offset = int(rng.integers(0, frame_step)) if frame_step > 1 else 0
            chosen = numbers[offset::frame_step]
            if max_frames is not None and len(chosen) > max_frames:
                chosen = chosen[:max_frames]
            frames.append((set_name, seq.name, chosen))
    return CrowdPlan(run, seed, everyone, household, select_enroll_candidates(enroll_seqs, everyone), frames)


class _EmbeddingCache:
    """Ten sam wycinek twarzy liczony raz — oba warianty galerii dostają identyczny embedding,
    a czas DeepFace jest liczony tylko przy pierwszym (prawdziwym) wywołaniu."""

    def __init__(self, embedder):
        self.embedder = embedder
        self.original = embedder.embed
        self.cache: dict[bytes, object] = {}

    def __call__(self, face_bgr):
        key = hashlib.blake2b(face_bgr.tobytes(), digest_size=16).digest() + bytes(str(face_bgr.shape), "ascii")
        if key not in self.cache:
            self.cache[key] = self.original(face_bgr)
        return self.cache[key]


class CrowdRunner:
    def __init__(self, sequences: dict[str, Sequence], yolo_models: dict[str, Path], face_models: list[str],
                 out_dir: Path, conditions: list[str], use_augmentation: bool = True, log=print):
        self.sequences = sequences
        self.out_dir = out_dir
        self.raw_dir = out_dir / "raw"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.conditions = conditions
        self.yolo_models = yolo_models
        self.log = log
        # galerie i modele twarzy budujemy kodem głównego benchmarku
        self.base = BenchmarkRunner(sequences, yolo_models, face_models, out_dir, conditions=conditions,
                                    use_augmentation=use_augmentation, log=log)

    def run(self, plan: CrowdPlan) -> None:
        faces = self.base._face_models()
        (self.raw_dir / f"plan_run{plan.run}.json").write_text(json.dumps({
            "run": plan.run, "seed": plan.seed, "everyone": plan.everyone, "household_mieszany": plan.household,
            "frames": {f"{s}:{q}": len(f) for s, q, f in plan.frames}}, indent=2), encoding="utf-8")
        enroll_plan = RunPlan(plan.run, plan.seed, plan.everyone, [], plan.enroll_candidates, [], [])

        for yolo_name, yolo_path in self.yolo_models.items():
            tag = f"run{plan.run}_{yolo_name.replace('/', '-')}"
            done = self.raw_dir / f"{tag}.done"
            if done.exists():
                self.log(f"[przebieg {plan.run}] {yolo_name}: już policzone — pomijam")
                continue
            for stale in self.raw_dir.glob(f"*_{tag}.csv"):
                stale.unlink()
            self.log(f"[przebieg {plan.run}] YOLO {yolo_name}")
            detector = TimedYoloDetector(str(yolo_path), confidence=cfg.YOLO_CONFIDENCE)
            detector.load()

            gallery_rows = self.base._build_galleries(enroll_plan, detector, faces, yolo_name)
            _append_csv(self.raw_dir / f"gallery_{tag}.csv", gallery_rows)
            galleries = {ctx.name: {
                "domownicy": dict(ctx.gallery),
                "mieszany": {k: v for k, v in ctx.gallery.items() if k in set(plan.household)},
            } for ctx in faces}

            for condition in self.conditions:
                frame_rows, event_rows = self._run_condition(plan, condition, detector, faces, galleries, yolo_name)
                _append_csv(self.raw_dir / f"crowd_frames_{tag}.csv", frame_rows)
                _append_csv(self.raw_dir / f"crowd_events_{tag}.csv", event_rows)
                self.log(f"    {condition}: {len({(r['sequence'], r['frame']) for r in frame_rows})} klatek")
            done.write_text("ok", encoding="utf-8")

    def _tracker(self, name: str) -> IncidentEventTracker:
        return IncidentEventTracker(name, grace_seconds=cfg.GRACE_SECONDS, max_event_seconds=cfg.MAX_EVENT_SECONDS,
                                    min_suspicious_frames=cfg.PROFILE.min_suspicious_frames,
                                    min_unknown_frames=cfg.PROFILE.min_unknown_frames,
                                    known_override_ratio=cfg.PROFILE.known_override_ratio)

    def _run_condition(self, plan: CrowdPlan, condition: str, detector, faces, galleries, yolo_name):
        frame_rows: list[dict] = []
        event_rows: list[dict] = []
        base = {"run": plan.run, "seed": plan.seed, "condition": condition, "yolo": yolo_name}
        for set_name, seq_name, frames in plan.frames:
            seq = self.sequences[seq_name]
            trackers = {(ctx.name, m): self._tracker(seq_name) for ctx in faces for m in MODES}
            summaries: dict[tuple[str, str], list] = {k: [] for k in trackers}
            first_alarm: dict[tuple[str, str], float | None] = {k: None for k in trackers}
            names_seen: dict[tuple[str, str], Counter] = {k: Counter() for k in trackers}
            start = frames[0] if frames else 0

            for frame in frames:
                image = load_frame(seq, frame, condition, plan.seed)
                persons, heads = detector.detect(image)
                yolo_ms = detector.last_ms
                sides = []
                for h in heads:
                    crop = crop_box(image, h.box, cfg.FACE_CROP_MARGIN)
                    sides.append(int(min(crop.shape[:2])) if crop.size else 0)
                readable_size = sum(1 for s in sides if s >= cfg.MIN_FACE_SIZE)
                gt_faces = seq.gt.get(frame, [])
                gt_hit = sum(1 for f in gt_faces if f.eye_center is not None
                             and any(box_contains_point(h.box, f.eye_center) for h in heads))
                det = {"set": set_name, "sequence": seq_name, "camera": seq.camera, "frame": frame,
                       "n_persons": len(persons), "n_heads": len(heads), "heads_readable_size": readable_size,
                       "heads_over_cap": max(0, len(heads) - cfg.MAX_FACES_PER_FRAME),
                       "gt_faces": len(gt_faces), "gt_heads_hit": gt_hit, "yolo_ms": round(yolo_ms, 3)}
                timestamp = frame / cfg.FPS_DATASET

                for ctx in faces:
                    cache = _EmbeddingCache(ctx.embedder)
                    ctx.embedder.embed = cache       # instancja: pipeline aplikacji woła self.embedder.embed
                    ctx.embedder.reset_timer()
                    try:
                        for mode in MODES:
                            ctx.gallery = galleries[ctx.name][mode]
                            results = ctx.pipeline._recognize_faces(image, heads)   # kod aplikacji
                            subjects = group_subjects(persons, results)
                            verdict = compute_verdict(True, subjects)
                            analysis = FrameAnalysis(seq_name, timestamp, True, True, subjects, verdict)
                            key = (ctx.name, mode)
                            upd = trackers[key].update(analysis)
                            if upd.summary is not None:
                                summaries[key].append(upd.summary)
                                if upd.summary.should_report and first_alarm[key] is None:
                                    first_alarm[key] = (frame - start) / cfg.FPS_DATASET
                            status = Counter(r.status for r in results)
                            known_names = [r.name for r in results if r.status is FaceStatus.KNOWN and r.name]
                            names_seen[key].update(set(known_names))
                            dup = sum(c - 1 for c in Counter(known_names).values() if c > 1)
                            frame_rows.append({**base, **det, "face_model": ctx.name, "mode": mode,
                                               "known": status.get(FaceStatus.KNOWN, 0),
                                               "unknown": status.get(FaceStatus.UNKNOWN, 0),
                                               "unreadable": status.get(FaceStatus.UNREADABLE, 0),
                                               "duplicate_names": dup, "names": ";".join(sorted(known_names)),
                                               "verdict": verdict.value,
                                               "embed_ms": round(ctx.embedder.elapsed_ms, 3),
                                               "embed_calls": ctx.embedder.calls})
                    finally:
                        del ctx.embedder.embed          # przywróć metodę klasy

            for key, tracker in trackers.items():
                final = tracker.flush()
                if final is not None:
                    summaries[key].append(final)
                    if final.should_report and first_alarm[key] is None:
                        first_alarm[key] = (frames[-1] - start) / cfg.FPS_DATASET
                fm, mode = key
                reported = [s for s in summaries[key] if s.should_report]
                gallery_size = len(galleries[fm][mode])
                recognized = sorted(n for n, c in names_seen[key].items() if c >= 2)
                event_rows.append({**base, "set": set_name, "sequence": seq_name, "camera": seq.camera,
                                   "face_model": fm, "mode": mode, "frames": len(frames),
                                   "incidents": len(summaries[key]), "alarms": len(reported),
                                   "alarm_unknown_face": sum(1 for s in reported if s.reason.value == "unknown_face"),
                                   "alarm_no_face": sum(1 for s in reported if s.reason.value == "no_face"),
                                   "first_alarm_s": "" if first_alarm[key] is None else round(first_alarm[key], 2),
                                   "gallery_size": gallery_size, "recognized_people": len(recognized),
                                   "recognized_names": ";".join(recognized)})
        return frame_rows, event_rows


# --------------------------------------------------------------------------------------------
# Metryki i raport
# --------------------------------------------------------------------------------------------
_KEYS = ["set", "condition", "yolo", "face_model", "mode", "run"]


def _load(raw_dir: Path, kind: str) -> pd.DataFrame:
    files = sorted(raw_dir.glob(f"crowd_{kind}_*.csv"))
    return pd.concat([pd.read_csv(f, dtype={"names": str, "recognized_names": str}) for f in files],
                     ignore_index=True) if files else pd.DataFrame()


def crowd_metrics(raw_dir: Path) -> pd.DataFrame:
    fr, ev = _load(raw_dir, "frames"), _load(raw_dir, "events")
    if fr.empty:
        raise RuntimeError(f"Brak surowych wyników w {raw_dir}")
    rows = []
    for key, g in fr.groupby(_KEYS):
        occupied = g[g.n_heads + g.n_persons > 0]
        heads = g.n_heads.sum()
        ms = g.yolo_ms + g.embed_ms
        e = ev.set_index(_KEYS).loc[[key]] if key in ev.set_index(_KEYS).index else pd.DataFrame()
        first = pd.to_numeric(e["first_alarm_s"], errors="coerce") if len(e) else pd.Series(dtype=float)
        gt_faces = g.gt_faces.sum()
        rows.append({**dict(zip(_KEYS, key)),
                     "frames": len(g), "frames_with_people": len(occupied),
                     "persons_per_frame": occupied.n_persons.mean() if len(occupied) else 0.0,
                     "heads_per_frame": occupied.n_heads.mean() if len(occupied) else 0.0,
                     "max_heads": int(g.n_heads.max()),
                     "readable_heads_per_frame": occupied.heads_readable_size.mean() if len(occupied) else 0.0,
                     "heads_over_cap_rate": g.heads_over_cap.sum() / heads if heads else np.nan,
                     "known_rate": g.known.sum() / heads if heads else np.nan,
                     "unknown_rate": g.unknown.sum() / heads if heads else np.nan,
                     "unreadable_rate": g.unreadable.sum() / heads if heads else np.nan,
                     "identity_conflict_frames": (g.duplicate_names > 0).mean(),
                     "suspicious_frames": g.verdict.isin(["unknown", "no_face"]).mean(),
                     "alarms_per_sequence": e["alarms"].mean() if len(e) else np.nan,
                     "sequences_with_alarm": (e["alarms"] > 0).mean() if len(e) else np.nan,
                     "first_alarm_s": first.mean() if first.notna().any() else np.nan,
                     "recognized_share": (e["recognized_people"] / e["gallery_size"]).mean() if len(e) else np.nan,
                     "head_recall_gt": g.gt_heads_hit.sum() / gt_faces if gt_faces else np.nan,
                     "frame_ms": ms.mean(), "frame_ms_p95": ms.quantile(0.95),
                     "pipeline_fps": 1000.0 / ms.mean() if ms.mean() else np.nan})
    df = pd.DataFrame(rows)
    metric_cols = [c for c in df.columns if c not in _KEYS]
    agg = df.groupby([k for k in _KEYS if k != "run"])[metric_cols].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["runs"] = df.groupby([k for k in _KEYS if k != "run"])["run"].nunique()
    return agg.reset_index()


def _speed_by_faces(raw_dir: Path, path: Path):
    import report as R
    import matplotlib.pyplot as plt

    fr = _load(raw_dir, "frames")
    fr = fr[(fr["mode"] == "mieszany") & (fr["condition"] == "day")]
    if fr.empty:
        return
    fms = sorted(fr.face_model.unique())
    fig, axes = plt.subplots(1, len(fms), figsize=(6 * len(fms), 4.2), squeeze=False, sharey=True)
    for ax, fm in zip(axes[0], fms):
        d = fr[fr.face_model == fm]
        for i, yolo in enumerate(sorted(d.yolo.unique())):
            g = d[d.yolo == yolo].assign(ms=lambda x: x.yolo_ms + x.embed_ms).groupby("n_heads")["ms"].mean()
            ax.plot(g.index, g.values, "-o", ms=4, color=R.SERIES[i % len(R.SERIES)], label=yolo)
        ax.axvline(cfg.MAX_FACES_PER_FRAME, color=R.INK2, ls="--", lw=1, label="limit twarzy na klatkę")
        ax.set_xlabel("głowy wykryte na klatce")
        ax.set_title(f"Czas klatki vs liczba twarzy — {fm}")
    axes[0, 0].set_ylabel("ms / klatkę (YOLO + DeepFace)")
    axes[0, 0].legend(fontsize=8)
    R._save(fig, path)


def _bars(summary: pd.DataFrame, path: Path):
    import report as R
    import matplotlib.pyplot as plt

    d = summary[(summary["mode"] == "mieszany") & (summary["condition"] == "day")]
    if d.empty:
        return
    d = d.assign(label=d.yolo + " + " + d.face_model)
    labels = sorted(d.label.unique())
    fig, axes = plt.subplots(1, 2, figsize=(14, 0.45 * len(labels) + 2.2), sharey=True)
    for ax, (set_name, set_label) in zip(axes, SETS.items()):
        s = d[d["set"] == set_name].set_index("label").reindex(labels)
        left = np.zeros(len(labels))
        for col, name, color in (("known_rate", "domownik", R.SERIES[2]), ("unknown_rate", "obcy", R.SERIES[1]),
                                 ("unreadable_rate", "nieczytelna", R.GRID)):
            v = s[f"{col}_mean"].fillna(0).to_numpy() * 100
            ax.barh(labels, v, left=left, color=color, label=name, height=0.7)
            left += v
        ax.set_xlim(0, 100)
        ax.set_title(f"Status wykrytych głów — {set_label}")
        ax.set_xlabel("[%] głów")
        ax.grid(axis="y", visible=False)
    axes[0].legend(loc="lower right", fontsize=8)
    R._save(fig, path)


def build_crowd_report(out_dir: Path, meta: dict | None = None) -> Path:
    import report as R

    meta = meta or {}
    if (out_dir / "meta.json").exists():
        meta = {**json.loads((out_dir / "meta.json").read_text(encoding="utf-8")), **meta}
    summary = crowd_metrics(out_dir / "raw")
    (out_dir / "tables").mkdir(exist_ok=True)
    (out_dir / "charts").mkdir(exist_ok=True)
    summary.to_csv(out_dir / "tables" / "crowd_summary.csv", index=False, encoding="utf-8")
    _speed_by_faces(out_dir / "raw", out_dir / "charts" / "01_czas_vs_liczba_twarzy.png")
    _bars(summary, out_dir / "charts" / "02_statusy_glow.png")

    f = R._fmt
    lines = ["# Test tłumu — ChokePoint P2E_S5 vs pojedyncze przejścia P2E_S2", "",
             f"- Data: {meta.get('finished', '')}",
             f"- Sekwencje tłumu: {', '.join(meta.get('crowd_sequences', []))}",
             f"- Sekwencje odniesienia: {', '.join(meta.get('baseline_sequences', []))}",
             f"- Rejestracja: {', '.join(meta.get('enroll_sequences', []))} · przebiegi: {meta.get('repeats')} · "
             f"krok klatek: {meta.get('frame_step')} · limit twarzy na klatkę: {cfg.MAX_FACES_PER_FRAME}",
             f"- Sprzęt: {meta.get('hardware', '')}", "",
             "> ChokePoint nie zawiera pozycji oczu dla S5, więc tłum jest oceniany bez etykiet: wariant **mieszany** "
             f"(zarejestrowanych {meta.get('household')} osób, reszta to obcy — alarm oczekiwany) i **domownicy** "
             "(zarejestrowani wszyscy z P2E_S1 — alarm niepożądany, o ile tłum tworzą te same osoby). "
             "Konflikt tożsamości = to samo imię na dwóch głowach w jednej klatce (zawsze błąd).", ""]
    for cond in sorted(summary.condition.unique()):
        lines += [f"## Warunki: {R.COND_LABEL.get(cond, cond)}", "",
                  "| Zestaw | Galeria | YOLO | Model twarzy | Głowy / kl. | Czytelne / kl. | Odcięte limitem [%] | "
                  "Domownik [%] | Obcy [%] | Nieczytelna [%] | Konflikty tożsamości [% kl.] | Rozpoznani z galerii [%] | "
                  "Sekwencje z alarmem [%] | 1. alarm [s] | ms / kl. | FPS |",
                  "|" + "---|" * 16]
        d = summary[summary.condition == cond].sort_values(["set", "mode", "yolo", "face_model"], ascending=[False, True, True, True])
        for _, r in d.iterrows():
            lines.append(
                f"| {SETS.get(r['set'], r['set'])} | {r['mode']} | {r.yolo} | {r.face_model} | "
                f"{f(r.heads_per_frame_mean, r.heads_per_frame_std, pct=False, nd=2)} | "
                f"{f(r.readable_heads_per_frame_mean, r.readable_heads_per_frame_std, pct=False, nd=2)} | "
                f"{f(r.heads_over_cap_rate_mean, r.heads_over_cap_rate_std)} | {f(r.known_rate_mean, r.known_rate_std)} | "
                f"{f(r.unknown_rate_mean, r.unknown_rate_std)} | {f(r.unreadable_rate_mean, r.unreadable_rate_std)} | "
                f"{f(r.identity_conflict_frames_mean, r.identity_conflict_frames_std)} | "
                f"{f(r.recognized_share_mean, r.recognized_share_std)} | "
                f"{f(r.sequences_with_alarm_mean, r.sequences_with_alarm_std)} | "
                f"{f(r.first_alarm_s_mean, r.first_alarm_s_std, pct=False)} | "
                f"{f(r.frame_ms_mean, r.frame_ms_std, pct=False)} | {f(r.pipeline_fps_mean, r.pipeline_fps_std, pct=False)} |")
        lines.append("")
    lines += ["## Wykresy", ""]
    for png in sorted((out_dir / "charts").glob("*.png")):
        lines.append(f"![{png.stem}](charts/{png.name})")
    lines.append("")
    report_path = out_dir / "RAPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
