"""Statystyki komponentów: osobno YOLO, osobno model twarzy (DeepFace) i wpływ wycięcia YOLO na rozpoznawanie.

Problem: w benchmarku całego systemu wynik DeepFace zależy od tego, jak YOLO wycięło twarz.
Rozwiązanie — trzy poziomy:

  1. SAM MODEL TWARZY   wycinek wzorcowy liczony z ground truth (pozycje oczu), bez YOLO. Każdy model
                        twarzy dostaje identyczne piksele, więc różnice wynikają tylko z modelu.
  2. SAMO YOLO          precyzja / recall / F1 głowy, recall osoby, fałszywe detekcje na pustych klatkach,
                        jakość ramki (IoU z ramką wzorcową, przesunięcie oczu od środka), czas.
  3. WPŁYW WYCIĘCIA     jeden stały model twarzy (domyślnie model aplikacji, SFace) na wycinkach z każdego YOLO
                        vs na wycinku wzorcowym. Różnica = strata spowodowana przez wycięcie danego YOLO.

Ramka wzorcowa: środek = środek oczu przesunięty w dół, szerokość/wysokość = stała × rozstaw oczu.
Stałe są kalibrowane (mediana) na ramkach „head” domyślnego YOLO aplikacji, czyli wycinek wzorcowy ma
taką geometrię, jaką YOLO daje średnio — ale bez jego błędów na pojedynczych klatkach. Potem ten sam
`crop_box` z marginesem co w aplikacji.

    python component_benchmark.py                               # p1 i p2, model aplikacji, 8 YOLO (4 bazowe + 4 nocne)
    python component_benchmark.py --extra-face-models           # + ArcFace, SFace, VGG-Face, GhostFaceNet
    python component_benchmark.py --levels face                 # tylko poziom 1 (bez YOLO, najszybszy)
    python component_benchmark.py --report-only results\\komponenty_<data>

Wyniki: results/komponenty_<data>/<scenariusz>/KOMPONENTY_RAPORT.md + tables/*.csv + charts/*.png
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import bench_config as cfg
from chokepoint import build_passes, discover, read_image
from metrics import THRESHOLDS, curve_summary
from progress import say, track

LEVELS = ("face", "yolo", "crop")
DEFAULT_GEOMETRY = {"w": 2.6, "h": 3.2, "dy": 0.35}   # gdy kalibracja niemożliwa (wielokrotności rozstawu oczu)


# --------------------------------------------------------------------------------------------
# Dane
# --------------------------------------------------------------------------------------------
def collect_items(sequences, scenario, frames_per_pass: int, rng_seed: int):
    """Zdjęcia rejestracji (S1, dzień) i próbki testowe (twarz osoby na klatce) dla scenariusza."""
    from runner import scenario_sequences

    enroll_seqs = scenario_sequences(sequences, scenario, "enroll")
    probe_seqs = scenario_sequences(sequences, scenario, "probe")
    if not enroll_seqs or not probe_seqs:
        return None
    enroll_ids = {f.person_id for s in enroll_seqs for fs in s.gt.values() for f in fs}
    probe_ids = {f.person_id for s in probe_seqs for fs in s.gt.values() for f in fs}
    candidates = sorted(enroll_ids & probe_ids)

    enroll = {}
    for pid in candidates:
        items = [(s.name, n, f) for s in enroll_seqs for n, fs in s.gt.items() for f in fs
                 if f.person_id == pid and n in s.frame_files and f.left_eye and f.right_eye]
        items.sort(key=lambda x: x[2].eye_distance, reverse=True)
        chosen = []
        for it in items:
            if all(it[0] != c[0] or abs(it[1] - c[1]) >= 10 for c in chosen):
                chosen.append(it)
            if len(chosen) >= cfg.ENROLL_SAMPLES_PER_PERSON * 3:
                break
        enroll[pid] = chosen

    probes = []
    for seq in probe_seqs:
        for p in build_passes(seq, cfg.PASS_GAP_FRAMES):
            frames = p.frames[::cfg.FRAME_STEP] or p.frames[:1]
            idx = np.unique(np.linspace(0, len(frames) - 1, min(frames_per_pass, len(frames))).round().astype(int))
            for n in (frames[i] for i in idx):
                gt = next((f for f in seq.gt[n] if f.person_id == p.person_id), None)
                if gt and gt.left_eye and gt.right_eye:
                    probes.append({"sequence": seq.name, "frame": n, "person_id": p.person_id, "gt": gt})

    rng = np.random.default_rng(rng_seed)
    background = []
    for seq in probe_seqs:
        bg = seq.background_frames
        if bg:
            background += [(seq.name, int(n)) for n in rng.choice(bg, min(cfg.BACKGROUND_FRAMES_PER_SEQUENCE, len(bg)), replace=False)]
    return {"candidates": candidates, "enroll": enroll, "probes": probes, "background": background,
            "probe_ids": sorted(probe_ids)}


def load(sequences, seq_name, frame, condition):
    from runner import load_frame
    return load_frame(sequences[seq_name], frame, condition, cfg.BASE_SEED)


def ref_box(gt, geom, shape):
    cx, cy = gt.eye_center
    d = gt.eye_distance
    w, h = geom["w"] * d, geom["h"] * d
    cy = cy + geom["dy"] * d
    H, W = shape[:2]
    return (int(max(0, cx - w / 2)), int(max(0, cy - h / 2)), int(min(W, cx + w / 2)), int(min(H, cy + h / 2)))


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def head_for(heads, point):
    from ai.types import box_area, box_contains_point
    hits = [h for h in heads if box_contains_point(h.box, point)]
    return min(hits, key=lambda h: box_area(h.box)) if hits else None


def calibrate(sequences, data, detector, n=300):
    """Mediana geometrii ramki głowy względem oczu na klatkach dziennych."""
    rows = []
    items = [(p["sequence"], p["frame"], p["gt"]) for p in data["probes"]]
    items += [it for v in data["enroll"].values() for it in v]
    rng = np.random.default_rng(0)
    for i in track(rng.permutation(len(items))[:n], "  kalibracja ramki wzorcowej"):
        seq, frame, gt = items[i]
        if gt.eye_distance < 8:
            continue
        _, heads = detector.detect(read_image(sequences[seq].frame_files[frame]))
        h = head_for(heads, gt.eye_center)
        if h is None:
            continue
        x1, y1, x2, y2 = h.box
        d = gt.eye_distance
        rows.append(((x2 - x1) / d, (y2 - y1) / d, ((y1 + y2) / 2 - gt.eye_center[1]) / d))
    if len(rows) < 20:
        return dict(DEFAULT_GEOMETRY, source="domyślna (za mało dopasowań do kalibracji)", n=len(rows))
    a = np.median(np.array(rows), axis=0)
    return {"w": float(a[0]), "h": float(a[1]), "dy": float(a[2]), "source": f"kalibracja na {cfg.DEFAULT_YOLO}", "n": len(rows)}


# --------------------------------------------------------------------------------------------
# Embeddingi i macierz odległości
# --------------------------------------------------------------------------------------------
def gallery_matrix(person_crops: dict, embedder, label: str = "galeria") -> dict[str, np.ndarray]:
    from runner import embed_gallery
    out = {}
    for pid, crops in track(list(person_crops.items()), label):
        g = embed_gallery(crops[: cfg.ENROLL_SAMPLES_PER_PERSON], embedder, cfg.USE_AUGMENTATION)
        if g is not None:
            out[pid] = g / np.linalg.norm(g, axis=1, keepdims=True).clip(1e-12)
    return out


def distance_matrix(vectors: list, gallery: dict[str, np.ndarray], persons: list[str]) -> np.ndarray:
    """D[i, j] = min odległość kosinusowa próbki i do zdjęć osoby j (jak FaceMatcher). NaN = brak embeddingu."""
    D = np.full((len(vectors), len(persons)), np.nan, dtype=np.float32)
    for i, v in enumerate(vectors):
        if v is None:
            continue
        q = np.asarray(v, np.float32)
        q = q / max(np.linalg.norm(q), 1e-12)
        for j, pid in enumerate(persons):
            if pid in gallery:
                D[i, j] = float((1 - gallery[pid] @ q).min())
    return D


def embed_all(crops, embedder, label: str = "osadzanie twarzy"):
    vecs, t = [], []
    for c in track(crops, label):
        if c is None or c.size == 0 or min(c.shape[:2]) < cfg.MIN_FACE_SIZE:
            vecs.append(None)
            continue
        s = time.perf_counter()
        vecs.append(embedder.embed(c))
        t.append((time.perf_counter() - s) * 1000)
    return vecs, (float(np.mean(t)) if t else float("nan"))


# --------------------------------------------------------------------------------------------
# Metryki rozpoznawania z macierzy odległości (dla jednego losowania domowników)
# --------------------------------------------------------------------------------------------
def _roc_auc(gen, imp):
    if not len(gen) or not len(imp):
        return np.nan
    s = np.sort(imp)
    greater = len(s) - np.searchsorted(s, gen, side="right")
    ties = np.searchsorted(s, gen, side="right") - np.searchsorted(s, gen, side="left")
    return float(np.mean((greater + 0.5 * ties) / len(s)))


def _tar_at_far(gen, imp, far):
    if not len(gen) or not len(imp):
        return np.nan
    t = np.quantile(imp, far)
    return float(np.mean(gen <= t))


def _eer(gen, imp):
    if not len(gen) or not len(imp):
        return np.nan
    ts = np.quantile(np.concatenate([gen, imp]), np.linspace(0, 1, 801))
    frr = np.array([np.mean(gen > t) for t in ts])
    far = np.array([np.mean(imp <= t) for t in ts])
    i = int(np.argmin(np.abs(frr - far)))
    return float((frr[i] + far[i]) / 2)


def recognition_metrics(D, probe_ids, persons, household, threshold, end_to_end_mask=None) -> dict:
    """D: próbki × osoby. Liczone na próbkach z embeddingiem; *_e2e liczy brak twarzy jako błąd."""
    cols = [persons.index(h) for h in household if h in persons]
    hh_set = set(household)
    Dh = D[:, cols]
    readable = ~np.isnan(Dh).all(axis=1)
    is_hh = np.array([p in hh_set for p in probe_ids])
    own = np.array([persons.index(p) if p in hh_set else -1 for p in probe_ids])

    g_mask = is_hh & readable
    s_mask = ~is_hh & readable
    nearest = np.where(readable, np.nanargmin(np.where(np.isnan(Dh), np.inf, Dh), axis=1), -1)
    nearest_id = np.array([cols[k] if k >= 0 else -1 for k in nearest])
    d_best = np.where(readable, np.nanmin(np.where(np.isnan(Dh), np.inf, Dh), axis=1), np.nan)
    correct = nearest_id == own

    # weryfikacja 1:1 — pary (próbka, domownik): ta sama osoba vs inna
    gen = np.array([D[i, own[i]] for i in np.where(g_mask)[0]], dtype=float)
    imp = [Dh[i, k] for i in np.where(readable)[0] for k, c in enumerate(cols) if c != own[i]]
    imp = np.array([x for x in imp if not np.isnan(x)], dtype=float)

    # zbiór otwarty (jak aplikacja): domownik rozpoznany poprawnie / obcy przyjęty
    hd, hc, sd = d_best[g_mask], correct[g_mask], d_best[s_mask]
    dir_ = np.array([np.mean(hc & (hd <= t)) if len(hd) else np.nan for t in THRESHOLDS])
    far = np.array([np.mean(sd <= t) if len(sd) else np.nan for t in THRESHOLDS])
    open_set = curve_summary(dir_, far)
    bal = (dir_ + (1 - far)) / 2
    best_i = int(np.nanargmax(bal)) if not np.all(np.isnan(bal)) else 0

    hh_ok = hc & (hd <= threshold)
    st_ok = sd > threshold
    res = {
        "n_household_probes": int(g_mask.sum()), "n_stranger_probes": int(s_mask.sum()),
        "readable_rate": float(readable.mean()) if len(readable) else np.nan,
        "rank1": float(hc.mean()) if len(hc) else np.nan,
        "ver_auc": _roc_auc(gen, imp), "ver_eer": _eer(gen, imp),
        "tar_far1": _tar_at_far(gen, imp, 0.01), "tar_far01": _tar_at_far(gen, imp, 0.001),
        "d_prime": float(abs(imp.mean() - gen.mean()) / np.sqrt((imp.var() + gen.var()) / 2))
        if len(gen) > 1 and len(imp) > 1 else np.nan,
        "genuine_mean": float(gen.mean()) if len(gen) else np.nan, "impostor_mean": float(imp.mean()) if len(imp) else np.nan,
        "open_auc": open_set["auc"], "open_eer": open_set["eer"], "dir_far1": open_set["dir_at_far1"],
        "accuracy_app": float((hh_ok.sum() + st_ok.sum()) / max(1, len(hh_ok) + len(st_ok))),
        "balanced_accuracy_app": float((hh_ok.mean() if len(hh_ok) else 0) / 2 + (st_ok.mean() if len(st_ok) else 0) / 2),
        "tar_app": float(hh_ok.mean()) if len(hh_ok) else np.nan,
        "far_app": float(1 - st_ok.mean()) if len(st_ok) else np.nan,
        "misid_app": float(np.mean(~hc & (hd <= threshold))) if len(hd) else np.nan,
        "best_balanced_accuracy": float(bal[best_i]), "best_threshold": float(THRESHOLDS[best_i]),
        "threshold_app": threshold,
    }
    if end_to_end_mask is not None:  # wszystkie próbki domowników, także bez wykrytej głowy
        allh = is_hh
        res["rank1_e2e"] = float((correct & readable)[allh].mean()) if allh.any() else np.nan
        res["tar_app_e2e"] = float((correct & readable & (np.nan_to_num(d_best, nan=9) <= threshold))[allh].mean()) if allh.any() else np.nan
    return res


def households(candidates, repeats):
    out = []
    for run in range(1, repeats + 1):
        rng = np.random.default_rng(cfg.BASE_SEED + run)
        k = min(cfg.HOUSEHOLD_SIZE, len(candidates) - 2)
        out.append((run, sorted(rng.choice(candidates, size=k, replace=False).tolist())))
    return out


# --------------------------------------------------------------------------------------------
# Poziomy
# --------------------------------------------------------------------------------------------
def level_face(sequences, data, geom, face_models, conditions, repeats, out, log):
    from ai.face_embedder import FaceEmbedder
    from ai.types import crop_box

    persons = data["candidates"]
    probe_ids = [p["person_id"] for p in data["probes"]]
    enroll_crops = {}
    for pid, items in data["enroll"].items():
        cs = []
        for seq, frame, gt in items:
            img = read_image(sequences[seq].frame_files[frame])
            c = crop_box(img, ref_box(gt, geom, img.shape), cfg.FACE_CROP_MARGIN)
            if c.size and min(c.shape[:2]) >= cfg.MIN_FACE_SIZE:
                cs.append(c.copy())
        enroll_crops[pid] = cs
    rows = []
    for cond in conditions:
        crops = []
        for p in track(data["probes"], f"    wczytywanie klatek ({cond})"):
            img = load(sequences, p["sequence"], p["frame"], cond)
            crops.append(crop_box(img, ref_box(p["gt"], geom, img.shape), cfg.FACE_CROP_MARGIN).copy())
        for name in face_models:
            cache = out / "cache" / f"face_{name}_{cond}.npz"
            if cache.exists():
                z = np.load(cache)
                D, ms = z["D"], float(z["ms"])
            else:
                log(f"    [twarz] {name} {cond}: ładowanie modelu ...")
                emb = FaceEmbedder(name, cfg.DEEPFACE_BACKEND)
                emb.load()
                gallery = gallery_matrix(enroll_crops, emb, f"    [twarz] {name} galeria")
                vecs, ms = embed_all(crops, emb, f"    [twarz] {name} {cond}")
                D = distance_matrix(vecs, gallery, persons)
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(cache, D=D, ms=ms)
            thr = cfg.face_threshold(name)
            for run, hh in households(persons, repeats):
                r = recognition_metrics(D, probe_ids, persons, hh, thr)
                rows.append({"level": "face", "face_model": name, "crop": "wzorcowy (GT)", "condition": cond,
                             "run": run, "embed_ms": ms, **r})
            log(f"    [twarz] {name:<12} {cond:<5} rank-1 {rows[-1]['rank1'] * 100:5.1f}%  AUC {rows[-1]['ver_auc']:.3f}  "
                f"acc(próg app) {rows[-1]['accuracy_app'] * 100:5.1f}%  {ms:.0f} ms/twarz")
    return rows


def level_yolo(sequences, data, geom, yolo_models, conditions, repeats, ref_face, out, log, do_crop):
    from ai.face_embedder import FaceEmbedder
    from ai.types import crop_box
    from runner import TimedYoloDetector

    persons = data["candidates"]
    probe_ids = [p["person_id"] for p in data["probes"]]
    frames = sorted({(p["sequence"], p["frame"]) for p in data["probes"]})
    emb = None
    if do_crop:
        emb = FaceEmbedder(ref_face, cfg.DEEPFACE_BACKEND)
        emb.load()
    det_rows, crop_rows = [], []
    for yname, path in yolo_models.items():
        det = TimedYoloDetector(str(path), confidence=cfg.YOLO_CONFIDENCE)
        det.load()
        log(f"  YOLO {yname}")
        enroll_crops = {}
        if do_crop:
            for pid, items in track(list(data["enroll"].items()), f"    [yolo] {yname} zdjęcia domowników"):
                cs = []
                for seq, frame, gt in items:
                    img = read_image(sequences[seq].frame_files[frame])
                    _, heads = det.detect(img)
                    h = heads[0] if heads else None          # jak FaceService.extract_face: największa głowa
                    if h is None or head_for([h], gt.eye_center) is None:
                        continue
                    c = crop_box(img, h.box, cfg.FACE_CROP_MARGIN)
                    if c.size and min(c.shape[:2]) >= cfg.MIN_FACE_SIZE:
                        cs.append(c.copy())
                enroll_crops[pid] = cs
            gallery = gallery_matrix(enroll_crops, emb, f"    [wycięcie] {yname} galeria")
        for cond in conditions:
            stats = {"gt": 0, "gt_hit": 0, "gt_person_hit": 0, "heads": 0, "heads_tp": 0, "ious": [], "offs": [],
                     "readable": 0, "ms": [], "bg_frames": 0, "bg_dets": 0}
            frame_heads = {}
            for seq, frame in track(frames, f"    [yolo] {yname} {cond}"):
                img = load(sequences, seq, frame, cond)
                persons_d, heads = det.detect(img)
                stats["ms"].append(det.last_ms)
                frame_heads[(seq, frame)] = (img, heads)
                gts = [f for f in sequences[seq].gt[frame] if f.eye_center is not None]
                used = set()
                for f in gts:
                    stats["gt"] += 1
                    h = head_for(heads, f.eye_center)
                    if head_for(persons_d, f.eye_center) is not None:
                        stats["gt_person_hit"] += 1
                    if h is None:
                        continue
                    stats["gt_hit"] += 1
                    used.add(id(h))
                    if f.left_eye and f.right_eye:
                        rb = ref_box(f, geom, img.shape)
                        stats["ious"].append(iou(h.box, rb))
                        bx = ((h.box[0] + h.box[2]) / 2, (h.box[1] + h.box[3]) / 2)
                        stats["offs"].append(np.hypot(bx[0] - f.eye_center[0], bx[1] - f.eye_center[1]) / max(1, h.box[2] - h.box[0]))
                    c = crop_box(img, h.box, cfg.FACE_CROP_MARGIN)
                    stats["readable"] += int(c.size > 0 and min(c.shape[:2]) >= cfg.MIN_FACE_SIZE)
                stats["heads"] += len(heads)
                stats["heads_tp"] += sum(1 for h in heads if id(h) in used)
            for seq, frame in track(data["background"], f"    [yolo] {yname} {cond} puste klatki"):
                p_d, h_d = det.detect(load(sequences, seq, frame, cond))
                stats["bg_frames"] += 1
                stats["bg_dets"] += len(p_d) + len(h_d)
            prec = stats["heads_tp"] / stats["heads"] if stats["heads"] else np.nan
            rec = stats["gt_hit"] / stats["gt"] if stats["gt"] else np.nan
            det_rows.append({"yolo": yname, "condition": cond, "head_precision": prec, "head_recall": rec,
                             "head_f1": 2 * prec * rec / (prec + rec) if prec and rec else 0.0,
                             "person_recall": stats["gt_person_hit"] / max(1, stats["gt"]),
                             "readable_rate": stats["readable"] / max(1, stats["gt"]),
                             "false_heads_per_frame": (stats["heads"] - stats["heads_tp"]) / max(1, len(frames)),
                             "bg_false_per_frame": stats["bg_dets"] / max(1, stats["bg_frames"]),
                             "iou_vs_ref": float(np.mean(stats["ious"])) if stats["ious"] else np.nan,
                             "iou_ge_05": float(np.mean(np.array(stats["ious"]) >= 0.5)) if stats["ious"] else np.nan,
                             "eye_offset": float(np.mean(stats["offs"])) if stats["offs"] else np.nan,
                             "yolo_ms": float(np.mean(stats["ms"])), "yolo_ms_p95": float(np.percentile(stats["ms"], 95)),
                             "n_faces_gt": stats["gt"], "n_frames": len(frames)})
            r = det_rows[-1]
            log(f"    [yolo]  {cond:<5} P {r['head_precision'] * 100:5.1f}%  R {r['head_recall'] * 100:5.1f}%  "
                f"IoU {r['iou_vs_ref']:.2f}  {r['yolo_ms']:.0f} ms/kl.")

            if do_crop:
                cache = out / "cache" / f"crop_{yname}_{ref_face}_{cond}.npz"
                if cache.exists():
                    z = np.load(cache)
                    D, ms = z["D"], float(z["ms"])
                else:
                    crops = []
                    for p in data["probes"]:
                        img, heads = frame_heads[(p["sequence"], p["frame"])]
                        h = head_for(heads, p["gt"].eye_center)
                        crops.append(None if h is None else crop_box(img, h.box, cfg.FACE_CROP_MARGIN).copy())
                    vecs, ms = embed_all(crops, emb, f"    [wycięcie] {yname} {cond}")
                    D = distance_matrix(vecs, gallery, persons)
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(cache, D=D, ms=ms)
                for run, hh in households(persons, repeats):
                    rr = recognition_metrics(D, probe_ids, persons, hh, cfg.face_threshold(ref_face), end_to_end_mask=True)
                    crop_rows.append({"level": "crop", "face_model": ref_face, "crop": yname, "condition": cond,
                                      "run": run, "embed_ms": ms, **rr})
                log(f"    [wycięcie {ref_face}] {cond:<5} rank-1 {crop_rows[-1]['rank1'] * 100:5.1f}%  "
                    f"AUC {crop_rows[-1]['ver_auc']:.3f}")
        del det
    return det_rows, crop_rows


# --------------------------------------------------------------------------------------------
# Raport
# --------------------------------------------------------------------------------------------
FACE_COLS = [("rank1", "rank-1", True), ("ver_auc", "AUC weryf.", False), ("ver_eer", "EER", True),
             ("tar_far1", "TAR@FAR1%", True), ("tar_far01", "TAR@FAR0,1%", True), ("dir_far1", "DIR@FAR1%", True),
             ("accuracy_app", "accuracy (próg app)", True), ("balanced_accuracy_app", "bal. acc. (próg app)", True),
             ("far_app", "FAR (próg app)", True), ("best_balanced_accuracy", "najl. bal. acc.", True),
             ("best_threshold", "najl. próg", False), ("d_prime", "d′", False), ("embed_ms", "ms/twarz", False)]
YOLO_COLS = [("head_precision", "precyzja głowy", True), ("head_recall", "recall głowy", True), ("head_f1", "F1 głowy", True),
             ("person_recall", "recall osoby", True), ("readable_rate", "czytelne (≥ min px)", True),
             ("false_heads_per_frame", "fałsz. głowy/kl.", False), ("bg_false_per_frame", "fałsz. na pustej kl.", False),
             ("iou_vs_ref", "IoU z ramką wzorc.", False), ("eye_offset", "przesunięcie oczu", False), ("yolo_ms", "ms/kl.", False)]


def _agg(df, keys, cols):
    num = [c for c, _, _ in cols if c in df]
    g = df.groupby(keys)[num].agg(["mean", "std"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    return g.reset_index()


def _cell(r, c, pct):
    m, s = r.get(f"{c}_mean", r.get(c)), r.get(f"{c}_std", np.nan)
    if pd.isna(m):
        return "–"
    if pct:
        return f"{m * 100:.1f}" + ("" if pd.isna(s) else f" ± {s * 100:.1f}") + "%"
    return f"{m:.3f}" + ("" if pd.isna(s) or s == 0 else f" ± {s:.3f}") if abs(m) < 10 else f"{m:.0f}"


def _table(df, first, cols):
    head = "| " + " | ".join([*first, *[lbl for _, lbl, _ in cols]]) + " |"
    lines = [head, "|" + "---|" * (len(first) + len(cols))]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join([str(r[k]) for k in first] + [_cell(r, c, p) for c, _, p in cols]) + " |")
    return lines


def build_component_report(out: Path) -> Path:
    from report import COND_COLOR, COND_LABEL, INK2, SERIES, _save, night_finetune_table, plt

    t, charts = out / "tables", out / "charts"
    charts.mkdir(exist_ok=True)
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    lines = [f"# Statystyki komponentów — {meta.get('scenario_label', '')}", "",
             f"Ramka wzorcowa: szer. {meta['geometry']['w']:.2f}×, wys. {meta['geometry']['h']:.2f}× rozstawu oczu, "
             f"środek {meta['geometry']['dy']:+.2f}× poniżej oczu ({meta['geometry']['source']}, n = {meta['geometry']['n']}). "
             f"Próbek testowych: {meta['n_probes']}, osób w galerii-kandydatach: {meta['n_candidates']}, przebiegi: {meta['repeats']} "
             "(różne losowania domowników). Rejestracja zawsze w dzień.", ""]

    if (t / "face_runs.csv").exists():
        f = pd.read_csv(t / "face_runs.csv")
        fa = _agg(f, ["face_model", "condition"], FACE_COLS).sort_values(["condition", "rank1_mean"], ascending=[True, False])
        fa.to_csv(t / "face_summary.csv", index=False)
        lines += ["## 1. Sam model twarzy (wycinek wzorcowy z ground truth — bez wpływu YOLO)", ""]
        for cond in fa.condition.unique():
            lines += [f"**{COND_LABEL.get(cond, cond)}**", "", *_table(fa[fa.condition == cond], ["face_model"], FACE_COLS), ""]
        models = list(dict.fromkeys(fa.face_model))
        metrics = [("rank1", "rank-1"), ("tar_far1", "TAR@FAR1%"), ("accuracy_app", "accuracy (próg app)"), ("ver_auc", "AUC")]
        fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 4.2), sharey=True)
        for ax, (m, lbl) in zip(np.atleast_1d(axes), metrics):
            conds = list(fa.condition.unique())
            w = 0.8 / len(conds)
            for i, cond in enumerate(conds):
                d = fa[fa.condition == cond].set_index("face_model").reindex(models)
                ax.barh(np.arange(len(models)) + (i - (len(conds) - 1) / 2) * w, d[f"{m}_mean"] * 100, w * 0.9,
                        xerr=d[f"{m}_std"].fillna(0) * 100, color=COND_COLOR.get(cond, SERIES[i]), label=COND_LABEL.get(cond, cond),
                        error_kw={"ecolor": INK2, "capsize": 2})
            ax.set_yticks(range(len(models)), models)
            ax.set_title(lbl)
            ax.set_xlim(0, 100)
        np.atleast_1d(axes)[0].legend(fontsize=8, loc="lower left")
        fig.suptitle("Sam model twarzy (wycinek wzorcowy), %")
        _save(fig, charts / "K1_modele_twarzy.png")
        lines += ["![modele twarzy](charts/K1_modele_twarzy.png)", ""]

    if (t / "yolo_runs.csv").exists():
        y = pd.read_csv(t / "yolo_runs.csv")
        ya = _agg(y, ["yolo", "condition"], YOLO_COLS).sort_values(["condition", "head_f1_mean"], ascending=[True, False])
        ya.to_csv(t / "yolo_summary.csv", index=False)
        lines += ["## 2. Samo YOLO (bez modelu twarzy)", ""]
        for cond in ya.condition.unique():
            lines += [f"**{COND_LABEL.get(cond, cond)}**", "", *_table(ya[ya.condition == cond], ["yolo"], YOLO_COLS), ""]
        lines += night_finetune_table(ya, t / "night_finetune.csv")
        if meta.get("training_metrics"):
            tm = pd.DataFrame(meta["training_metrics"])
            lines += ["Metryki z treningu (tabela_zbiorcza.csv, zbiór walidacyjny treningu):", "",
                      "| " + " | ".join(tm.columns) + " |", "|" + "---|" * len(tm.columns)]
            lines += ["| " + " | ".join(str(round(v, 4)) if isinstance(v, float) else str(v) for v in r) + " |" for r in tm.values]
            lines.append("")
        models = list(dict.fromkeys(ya.yolo))
        mets = [("head_precision", "precyzja"), ("head_recall", "recall"), ("head_f1", "F1"), ("iou_vs_ref", "IoU z wzorcem")]
        fig, axes = plt.subplots(1, len(mets), figsize=(4 * len(mets), 3.8), sharey=True)
        for ax, (m, lbl) in zip(axes, mets):
            conds = list(ya.condition.unique())
            w = 0.8 / len(conds)
            for i, cond in enumerate(conds):
                d = ya[ya.condition == cond].set_index("yolo").reindex(models)
                ax.barh(np.arange(len(models)) + (i - (len(conds) - 1) / 2) * w, d[f"{m}_mean"] * 100, w * 0.9,
                        color=COND_COLOR.get(cond, SERIES[i]), label=COND_LABEL.get(cond, cond))
            ax.set_yticks(range(len(models)), models)
            ax.set_title(lbl)
            ax.set_xlim(0, 100)
        axes[0].legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.1), ncol=2)
        fig.suptitle("Samo YOLO, %")
        _save(fig, charts / "K2_yolo.png")
        lines += ["![YOLO](charts/K2_yolo.png)", ""]

    if (t / "crop_runs.csv").exists():
        c = pd.read_csv(t / "crop_runs.csv")
        ref = meta["ref_face_model"]
        cols = [("rank1", "rank-1 (czytelne)", True), ("rank1_e2e", "rank-1 (wszystkie)", True), ("readable_rate", "czytelne", True),
                ("ver_auc", "AUC weryf.", False), ("tar_far1", "TAR@FAR1%", True), ("accuracy_app", "accuracy (próg app)", True)]
        allc = c
        if (t / "face_runs.csv").exists():
            f = pd.read_csv(t / "face_runs.csv")
            allc = pd.concat([f[f.face_model == ref], c], ignore_index=True)
        ca = _agg(allc, ["crop", "condition"], cols)
        base = ca[ca.crop == "wzorcowy (GT)"].set_index("condition")
        if not base.empty:
            ca["delta_rank1_pp"] = [(r.rank1_mean - base.loc[r.condition, "rank1_mean"]) * 100 if r.condition in base.index else np.nan
                                    for _, r in ca.iterrows()]
            ca["delta_auc"] = [r.ver_auc_mean - base.loc[r.condition, "ver_auc_mean"] if r.condition in base.index else np.nan
                               for _, r in ca.iterrows()]
        ca = ca.sort_values(["condition", "rank1_mean"], ascending=[True, False])
        ca.to_csv(t / "crop_summary.csv", index=False)
        lines += [f"## 3. Wpływ wycięcia YOLO na rozpoznawanie (stały model: {ref})", "",
                  "Ten sam model twarzy, różne wycinki. Wiersz „wzorcowy (GT)” to górna granica z poziomu 1; "
                  "Δ = strata przez wycięcie danego YOLO. „Wszystkie” liczy próbki bez wykrytej głowy jako błąd.", ""]
        for cond in ca.condition.unique():
            d = ca[ca.condition == cond]
            tab = _table(d, ["crop"], cols)
            if "delta_rank1_pp" in d:
                tab[0] = tab[0][:-1] + "| Δ rank-1 | Δ AUC |"
                tab[1] += "---|---|"
                for k, (_, r) in enumerate(d.iterrows()):
                    tab[2 + k] += f" {r.delta_rank1_pp:+.1f} pp | {r.delta_auc:+.3f} |"
            lines += [f"**{COND_LABEL.get(cond, cond)}**", "", *tab, ""]
        crops = [x for x in dict.fromkeys(ca.crop)]
        fig, ax = plt.subplots(figsize=(8, 0.5 * len(crops) + 2))
        conds = list(ca.condition.unique())
        w = 0.8 / len(conds)
        for i, cond in enumerate(conds):
            d = ca[ca.condition == cond].set_index("crop").reindex(crops)
            ax.barh(np.arange(len(crops)) + (i - (len(conds) - 1) / 2) * w, d.rank1_mean * 100, w * 0.9,
                    xerr=d.rank1_std.fillna(0) * 100, color=COND_COLOR.get(cond, SERIES[i]), label=COND_LABEL.get(cond, cond),
                    error_kw={"ecolor": INK2, "capsize": 2})
        ax.set_yticks(range(len(crops)), crops)
        ax.set_xlabel(f"rank-1 {ref}, %")
        ax.set_xlim(0, 100)
        ax.set_title("Wpływ wycięcia: ten sam model twarzy, wycinek wzorcowy vs wycinki YOLO")
        ax.legend(fontsize=8)
        _save(fig, charts / "K3_wplyw_wyciecia.png")
        lines += ["![wycięcie](charts/K3_wplyw_wyciecia.png)", ""]

    lines += ["## Objaśnienia", "",
              "- **rank-1**: odsetek próbek domowników, dla których najbliższa osoba w galerii to ta właściwa (identyfikacja w zbiorze zamkniętym, bez progu).",
              "- **AUC / EER weryf.**: weryfikacja 1:1 (próbka vs zdjęcia jednego domownika: ta sama osoba czy nie). AUC 1,0 = idealne rozdzielenie.",
              "- **TAR@FAR1% / 0,1%**: odsetek poprawnie przyjętych par tej samej osoby przy progu, który przepuszcza 1% / 0,1% par różnych osób.",
              "- **DIR@FAR1%**: zbiór otwarty jak w aplikacji: domownik rozpoznany poprawnie, przy progu, przy którym 1% obcych zostaje przyjętych.",
              "- **accuracy / bal. acc. (próg app)**: decyzja dokładnie jak FaceMatcher z progiem aplikacji: domownik → właściwe imię, obcy → odrzucony. "
              "Zbalansowana = średnia z obu grup (obcych jest zwykle więcej).",
              "- **najl. bal. acc. / najl. próg**: najlepszy wynik przy dowolnym progu; duża różnica względem progu aplikacji oznacza, że próg jest źle dobrany do tego modelu.",
              "- **d′**: rozdzielenie rozkładów odległości tej samej i różnych osób (im więcej, tym lepiej).",
              "- **precyzja głowy**: ramki „head”, w których są oczy osoby z ground truth / wszystkie ramki „head” (osoby bez oznaczonych oczu obniżają ją lekko).",
              "- **IoU z ramką wzorc.**, **przesunięcie oczu**: na ile ramka YOLO jest powtarzalna względem oczu (przesunięcie środka ramki od oczu / szerokość ramki).",
              ""]
    path = out / "KOMPONENTY_RAPORT.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def training_metrics(names):
    try:
        from app.config import settings
        p = Path(settings.TRAINED_YOLO_DIR) / "comperason" / "tabela_zbiorcza.csv"
        df = pd.read_csv(p)
        key = next(c for c in df.columns if df[c].astype(str).str.contains("|".join(names)).any())
        keep = [key] + [c for c in df.columns if any(s in c.lower() for s in ("map", "precision", "recall"))][:6]
        df = df[df[key].astype(str).str.contains("|".join(names))][keep]
        return json.loads(df.to_json(orient="records"))
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=cfg.DATASET_DIR)
    ap.add_argument("--scenarios", nargs="+", default=list(cfg.SCENARIOS))
    ap.add_argument("--levels", nargs="+", default=list(LEVELS), choices=LEVELS)
    ap.add_argument("--yolo", nargs="+", default=list(cfg.PRESELECTED_YOLO), help="'all' = wszystkie")
    ap.add_argument("--face-models", nargs="+", default=list(cfg.APP_FACE_MODELS))
    ap.add_argument("--extra-face-models", action="store_true")
    ap.add_argument("--ref-face-model", default=cfg.DEFAULT_FACE_MODEL, help="model twarzy do poziomu 3 (wpływ wycięcia)")
    ap.add_argument("--conditions", nargs="+", default=["day", "night"])
    ap.add_argument("--repeats", type=int, default=cfg.REPEATS)
    ap.add_argument("--frames-per-pass", type=int, default=4, help="ile klatek z każdego przejścia osoby")
    ap.add_argument("--no-calibrate", action="store_true", help="stała geometria ramki wzorcowej zamiast kalibracji")
    ap.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--report-only", type=Path, default=None)
    args = ap.parse_args()

    if args.report_only:
        for d in sorted(p.parent for p in args.report_only.rglob("meta.json")):
            print(build_component_report(d))
        return
    cfg.apply_device(args.device)

    face_models = list(dict.fromkeys(args.face_models + (list(cfg.EXTRA_FACE_MODELS) if args.extra_face_models else [])))
    yolo_all = cfg.available_yolo_models()
    unknown = [] if args.yolo == ["all"] else [k for k in args.yolo if k not in yolo_all]
    if unknown:
        raise SystemExit(f"Nieznane modele YOLO: {unknown}. Dostępne: {list(yolo_all)}")
    yolo = yolo_all if args.yolo == ["all"] else {k: yolo_all[k] for k in args.yolo}
    root = args.out or cfg.RESULTS_DIR / ("komponenty_" + datetime.now().strftime("%Y-%m-%d_%H%M"))
    sequences, _ = discover(args.dataset)
    t0 = time.perf_counter()

    for key in args.scenarios:
        sc = cfg.SCENARIOS[key]
        data = collect_items(sequences, sc, args.frames_per_pass, cfg.BASE_SEED)
        if not data:
            print(f"[{key}] brak danych — pomijam")
            continue
        out = root / key
        (out / "tables").mkdir(parents=True, exist_ok=True)
        print(f"\n[{key}] {sc.label}: {len(data['probes'])} próbek, {len(data['candidates'])} osób-kandydatów", flush=True)

        geom = dict(DEFAULT_GEOMETRY, source="domyślna", n=0)
        if not args.no_calibrate and cfg.DEFAULT_YOLO in yolo_all:
            from ai.yolo_detector import YoloDetector
            d = YoloDetector(str(yolo_all[cfg.DEFAULT_YOLO]), confidence=cfg.YOLO_CONFIDENCE)
            d.load()
            geom = calibrate(sequences, data, d)
            del d
        print(f"  ramka wzorcowa: {geom}", flush=True)

        meta = {"scenario": key, "scenario_label": sc.label, "geometry": geom, "n_probes": len(data["probes"]),
                "n_candidates": len(data["candidates"]), "repeats": args.repeats, "ref_face_model": args.ref_face_model,
                "face_models": face_models, "yolo": list(yolo), "conditions": args.conditions,
                "frames_per_pass": args.frames_per_pass, "training_metrics": training_metrics(list(yolo)),
                "hardware": f"{platform.platform()} · {platform.processor()}", "device": args.device}
        (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

        if "face" in args.levels:
            rows = level_face(sequences, data, geom, face_models, args.conditions, args.repeats, out, say)
            pd.DataFrame(rows).to_csv(out / "tables" / "face_runs.csv", index=False)
        if "yolo" in args.levels or "crop" in args.levels:
            det_rows, crop_rows = level_yolo(sequences, data, geom, yolo, args.conditions, args.repeats,
                                             args.ref_face_model, out, say, "crop" in args.levels)
            pd.DataFrame(det_rows).to_csv(out / "tables" / "yolo_runs.csv", index=False)
            if crop_rows:
                pd.DataFrame(crop_rows).to_csv(out / "tables" / "crop_runs.csv", index=False)
        print(f"  raport: {build_component_report(out)}", flush=True)
    print(f"\nGotowe w {(time.perf_counter() - t0) / 60:.1f} min. Wyniki: {root}")


if __name__ == "__main__":
    main()
