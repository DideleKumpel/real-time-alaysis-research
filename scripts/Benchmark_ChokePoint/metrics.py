"""Liczenie metryk z surowych CSV (results/<nazwa>/raw/*.csv)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

_trapz = getattr(np, "trapezoid", None) or np.trapz
THRESHOLDS = np.round(np.arange(0.0, 1.5001, 0.005), 4)


_ID_DTYPES = {"person_id": str, "raw_name": str, "pred_name": str}


def load_raw(raw_dir: Path) -> dict[str, pd.DataFrame]:
    frames = {}
    for kind in ("detections", "faces", "events", "gallery"):
        files = sorted(raw_dir.glob(f"{kind}_*.csv"))
        frames[kind] = pd.concat([pd.read_csv(f, dtype=_ID_DTYPES) for f in files], ignore_index=True) if files else pd.DataFrame()
    return frames


def _safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else float("nan")


# --------------------------------------------------------------------------------------------
# Detekcja (zależy tylko od YOLO)
# --------------------------------------------------------------------------------------------
def detection_metrics(det: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (cond, yolo, run), g in det.groupby(["condition", "yolo", "run"]):
        probe = g[g.kind == "probe"]
        bg = g[g.kind == "background"]
        ms = g["yolo_ms"].astype(float)
        rows.append({
            "condition": cond, "yolo": yolo, "run": run,
            "person_recall": probe["person_detected"].astype(float).mean(),
            "head_recall": probe["head_detected"].astype(float).mean(),
            "readable_rate": probe["readable_size"].astype(float).mean(),   # głowa wykryta i >= MIN_FACE_SIZE
            "false_heads_per_frame": probe["false_heads"].astype(float).mean(),
            "bg_false_detections_per_frame": (bg["n_persons"] + bg["n_heads"]).astype(float).mean() if len(bg) else np.nan,
            "yolo_ms": ms.mean(),
            "yolo_ms_p95": ms.quantile(0.95),
            "yolo_fps": _safe_div(1000.0, ms.mean()),
            "probe_frames": len(probe),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------
# Rozpoznawanie twarzy (klatka po klatce)
# --------------------------------------------------------------------------------------------
def open_set_curve(hh: pd.DataFrame, st: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """DIR(t) — domownik rozpoznany poprawnie przy progu t; FAR(t) — obcy przyjęty przy progu t.
    Liczone na czytelnych twarzach (jest embedding)."""
    hh = hh[hh["raw_distance"].notna()]
    st = st[st["raw_distance"].notna()]
    hd = hh["raw_distance"].astype(float).to_numpy()
    hc = (hh["raw_name"].astype(str) == hh["person_id"].astype(str)).to_numpy()
    sd = st["raw_distance"].astype(float).to_numpy()
    dir_ = np.array([np.mean(hc & (hd <= t)) if len(hd) else np.nan for t in THRESHOLDS])
    far = np.array([np.mean(sd <= t) if len(sd) else np.nan for t in THRESHOLDS])
    return dir_, far


def curve_summary(dir_: np.ndarray, far: np.ndarray) -> dict:
    if np.all(np.isnan(dir_)) or np.all(np.isnan(far)):
        return {"auc": np.nan, "eer": np.nan, "dir_at_far1": np.nan}
    order = np.argsort(far)
    f, d = far[order], dir_[order]
    f = np.concatenate([[0.0], f, [1.0]])
    d = np.concatenate([[0.0], d, [d[-1]]])
    auc = float(_trapz(d, f))
    i = int(np.nanargmin(np.abs((1 - dir_) - far)))
    eer = float((1 - dir_[i] + far[i]) / 2)
    ok = far <= 0.01
    dir_at_far1 = float(dir_[ok].max()) if ok.any() else 0.0
    return {"auc": auc, "eer": eer, "dir_at_far1": dir_at_far1}


def face_metrics(faces: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (cond, yolo, fm, run), g in faces.groupby(["condition", "yolo", "face_model", "run"]):
        hh = g[g.household == 1]
        st = g[g.household == 0]
        hh_read = hh[hh.status.isin(["known", "unknown"])]
        st_read = st[st.status.isin(["known", "unknown"])]
        dir_, far = open_set_curve(hh, st)
        curve = curve_summary(dir_, far)
        pipe_ms = (g["yolo_ms"].astype(float) + g["embed_ms"].astype(float))
        emb_calls = g["embed_calls"].astype(float).sum()
        rows.append({
            "condition": cond, "yolo": yolo, "face_model": fm, "run": run,
            # od końca do końca: wszystkie klatki domownika (także z niewykrytą/za małą głową)
            "tar_end_to_end": hh["correct_known"].astype(float).mean(),
            # wśród czytelnych twarzy
            "tar_readable": _safe_div(hh_read["correct_known"].sum(), len(hh_read)),
            "frr_readable": _safe_div((hh_read.status == "unknown").sum(), len(hh_read)),
            "misidentification": _safe_div(((hh_read.status == "known") & (hh_read.correct_known == 0)).sum(), len(hh_read)),
            "far_readable": _safe_div((st_read.status == "known").sum(), len(st_read)),
            "unreadable_rate": _safe_div((g.status == "unreadable").sum(), (g.status != "missed").sum()),
            **curve,
            "embed_ms_per_face": _safe_div(g["embed_ms"].astype(float).sum(), emb_calls),
            "pipeline_ms": pipe_ms.mean(),
            "pipeline_fps": _safe_div(1000.0, pipe_ms.mean()),
            "household_frames": len(hh), "stranger_frames": len(st),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------
# Zdarzenia (przejście osoby -> decyzja trackera)
# --------------------------------------------------------------------------------------------
def event_metrics(events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (cond, yolo, fm, run), g in events.groupby(["condition", "yolo", "face_model", "run"]):
        hh = g[g.household == 1]
        st = g[g.household == 0]
        tp = int(st.alarm.sum())                 # obcy -> alarm
        fn = int(len(st) - tp)
        fp = int(hh.alarm.sum())                 # domownik -> alarm (fałszywy)
        tn = int(len(hh) - fp)
        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        f1 = _safe_div(2 * precision * recall, precision + recall) if tp else 0.0
        first = pd.to_numeric(hh["first_recognition_s"], errors="coerce")
        rows.append({
            "condition": cond, "yolo": yolo, "face_model": fm, "run": run,
            "event_accuracy": _safe_div(tp + tn, len(g)),
            "event_f1": f1,
            "stranger_alarm_rate": recall,              # wykryci obcy
            "household_false_alarm_rate": _safe_div(fp, len(hh)),
            "alarm_precision": precision,
            "balanced_accuracy": np.nanmean([recall, _safe_div(tn, len(hh))]),
            "household_recognized_rate": float((first.notna()).mean()) if len(hh) else np.nan,
            "time_to_recognition_s": float(first.mean()) if first.notna().any() else np.nan,
            "no_face_alarms": int((g.reason == "no_face").sum()),
            "passes": len(g), "household_passes": len(hh), "stranger_passes": len(st),
        })
    return pd.DataFrame(rows)


def mean_std(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Średnia i odchylenie standardowe po przebiegach (kolumny <metryka>_mean, <metryka>_std)."""
    metric_cols = [c for c in df.columns if c not in keys + ["run"] and pd.api.types.is_numeric_dtype(df[c])]
    agg = df.groupby(keys)[metric_cols].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["runs"] = df.groupby(keys)["run"].nunique()
    return agg.reset_index()


def compute_all(raw_dir: Path) -> dict[str, pd.DataFrame]:
    raw = load_raw(raw_dir)
    if raw["detections"].empty:
        raise RuntimeError(f"Brak surowych wyników w {raw_dir}")
    det = detection_metrics(raw["detections"])
    face = face_metrics(raw["faces"])
    ev = event_metrics(raw["events"])
    combo = face.merge(ev, on=["condition", "yolo", "face_model", "run"], how="outer")
    return {
        "raw": raw,
        "detection_runs": det,
        "combo_runs": combo,
        "detection_summary": mean_std(det, ["condition", "yolo"]),
        "combo_summary": mean_std(combo, ["condition", "yolo", "face_model"]),
    }
