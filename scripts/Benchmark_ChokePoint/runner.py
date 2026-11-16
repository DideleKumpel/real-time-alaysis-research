"""Rdzeń benchmarku: dla każdej kombinacji YOLO × model twarzy przepuszcza klatki ChokePoint
przez te same klasy, których używa Guardian.Desktop, i zapisuje surowe wyniki do CSV.

Co jest brane wprost z aplikacji (bez kopiowania logiki):
  - ai.yolo_detector.YoloDetector            — detekcja osób i głów,
  - ai.face_embedder.FaceEmbedder            — DeepFace (detector_backend="skip"),
  - ai.face_matcher.FaceMatcher              — odległość kosinusowa + próg,
  - ai.pipeline.MonitoringPipeline._recognize_faces — wycięcie głowy, min. rozmiar, limit twarzy,
  - ai.types.group_subjects / compute_verdict        — werdykt klatki,
  - ai.augmentation.generate_variants        — warianty zdjęć przy rejestracji domownika,
  - app.services.event_tracker.IncidentEventTracker — decyzja o incydencie dla przejścia osoby.

Uproszczenie względem aplikacji: detektor ruchu jest pominięty (zakładamy, że przejście osoby
zawsze wywołuje ruch — w ChokePoint osoba idzie przez bramkę), więc YOLO działa na każdej
analizowanej klatce.
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

import bench_config as cfg
from chokepoint import FaceGT, PersonPass, Sequence, build_passes, read_image
from night import DEFAULT_NIGHT, frame_seed, simulate_night
from progress import say, track

from ai.augmentation import ORIGINAL, generate_variants          # noqa: E402
from ai.face_embedder import FaceEmbedder                        # noqa: E402
from ai.face_matcher import FaceMatcher                          # noqa: E402
from ai.pipeline import MonitoringPipeline                       # noqa: E402
from ai.types import (Detection, FaceStatus, FrameAnalysis,      # noqa: E402
                      box_area, box_contains_point, compute_verdict, crop_box, group_subjects)
from ai.yolo_detector import YoloDetector                        # noqa: E402
from app.services.event_tracker import IncidentEventTracker      # noqa: E402

CONDITIONS = ("day", "night")


# --------------------------------------------------------------------------------------------
# Opakowania mierzące czas / zapisujące surowe dopasowanie (dziedziczą po klasach aplikacji)
# --------------------------------------------------------------------------------------------
class TimedYoloDetector(YoloDetector):
    def detect(self, frame):
        start = time.perf_counter()
        result = super().detect(frame)
        self.last_ms = (time.perf_counter() - start) * 1000.0
        return result


class TimedFaceEmbedder(FaceEmbedder):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.elapsed_ms = 0.0
        self.calls = 0

    def embed(self, face_bgr):
        start = time.perf_counter()
        result = super().embed(face_bgr)
        self.elapsed_ms += (time.perf_counter() - start) * 1000.0
        self.calls += 1
        return result

    def reset_timer(self):
        self.elapsed_ms, self.calls = 0.0, 0


class RecordingMatcher(FaceMatcher):
    """Zwraca dokładnie to co FaceMatcher, a dodatkowo zapamiętuje najbliższą osobę BEZ progu
    (potrzebne do krzywych ROC / rozkładów odległości niezależnych od progu)."""

    def __init__(self, threshold: float):
        super().__init__(threshold)
        self._raw = FaceMatcher(float("inf"))
        self.records: list[tuple[str | None, float | None]] = []

    def match(self, embedding, known_faces):
        self.records.append(self._raw.match(embedding, known_faces))
        return super().match(embedding, known_faces)


class _NoDetector:
    """MonitoringPipeline wymaga detektora; tu używamy tylko _recognize_faces."""
    is_loaded = True

    def load(self):
        pass


@dataclass
class FaceModelCtx:
    name: str
    threshold: float
    embedder: TimedFaceEmbedder
    matcher: RecordingMatcher
    pipeline: MonitoringPipeline
    gallery: dict[str, np.ndarray] = field(default_factory=dict)


# --------------------------------------------------------------------------------------------
# Plan przebiegu (losowanie domowników i klatek — zależy tylko od ziarna)
# --------------------------------------------------------------------------------------------
@dataclass
class RunPlan:
    run: int
    seed: int
    household: list[str]
    strangers: list[str]
    enroll_candidates: dict[str, list[tuple[str, int, FaceGT]]]     # osoba -> [(sekwencja, klatka, gt)]
    probe_passes: list[tuple[PersonPass, list[int]]]                 # przejście -> analizowane klatki
    background: list[tuple[str, int]]                                # (sekwencja, klatka)


def scenario_sequences(sequences: dict[str, Sequence], scenario: "cfg.Scenario", role: str) -> list[Sequence]:
    return sorted((s for s in sequences.values() if scenario.matches(s, role)), key=lambda s: s.name)


def make_plan(sequences: dict[str, Sequence], run: int, seed: int, frame_step: int,
              household_size: int, max_passes: int | None, scenario: "cfg.Scenario | None" = None) -> RunPlan:
    scenario = scenario or cfg.SCENARIOS[cfg.DEFAULT_SCENARIO]
    rng = np.random.default_rng(seed)
    enroll_seqs = scenario_sequences(sequences, scenario, "enroll")
    probe_seqs = scenario_sequences(sequences, scenario, "probe")
    if not enroll_seqs or not probe_seqs:
        raise RuntimeError(f"Scenariusz {scenario.key}: potrzebne sekwencje {scenario.portal}{scenario.direction} "
                           f"z sesji {scenario.enroll_sessions} (rejestracja) i {scenario.probe_sessions} (testy).")

    enroll_ids = {f.person_id for s in enroll_seqs for faces in s.gt.values() for f in faces}
    probe_ids = {f.person_id for s in probe_seqs for faces in s.gt.values() for f in faces}
    candidates = sorted(enroll_ids & probe_ids)
    if len(candidates) < 4:
        raise RuntimeError(f"Za mało osób wspólnych dla rejestracji i testów ({len(candidates)}).")
    household_size = min(household_size, len(candidates) - 2)
    household = sorted(rng.choice(candidates, size=household_size, replace=False).tolist())
    strangers = sorted(probe_ids - set(household))

    # Kandydaci do rejestracji: klatki z sesji S1 z największym rozstawem oczu (twarz blisko i frontalnie),
    # co najmniej 10 klatek od siebie, żeby zdjęcia nie były identyczne.
    enroll_candidates: dict[str, list[tuple[str, int, FaceGT]]] = {}
    for pid in household:
        items = [(s.name, n, f) for s in enroll_seqs for n, faces in s.gt.items() for f in faces
                 if f.person_id == pid and n in s.frame_files]
        items.sort(key=lambda x: x[2].eye_distance, reverse=True)
        chosen: list[tuple[str, int, FaceGT]] = []
        for item in items:
            if all(item[0] != c[0] or abs(item[1] - c[1]) >= 10 for c in chosen):
                chosen.append(item)
            if len(chosen) >= cfg.ENROLL_SAMPLES_PER_PERSON * 5:
                break
        enroll_candidates[pid] = chosen

    probe_passes: list[tuple[PersonPass, list[int]]] = []
    background: list[tuple[str, int]] = []
    for seq in sorted(probe_seqs, key=lambda s: s.name):
        passes = build_passes(seq, cfg.PASS_GAP_FRAMES)
        if max_passes is not None and len(passes) > max_passes:
            idx = sorted(rng.choice(len(passes), size=max_passes, replace=False).tolist())
            passes = [passes[i] for i in idx]
        for p in passes:
            offset = int(rng.integers(0, frame_step)) if frame_step > 1 else 0
            frames = p.frames[offset::frame_step] or p.frames[:1]
            probe_passes.append((p, frames))
        bg = seq.background_frames
        if bg:
            k = min(cfg.BACKGROUND_FRAMES_PER_SEQUENCE, len(bg))
            background += [(seq.name, int(n)) for n in rng.choice(bg, size=k, replace=False)]

    return RunPlan(run, seed, household, strangers, enroll_candidates, probe_passes, background)


# --------------------------------------------------------------------------------------------
# Pomocnicze
# --------------------------------------------------------------------------------------------
def _target_box(boxes: list[Detection], point: tuple[float, float] | None) -> int | None:
    """Indeks najmniejszej ramki zawierającej środek oczu (jak przypisanie głowy do sylwetki w aplikacji)."""
    if point is None:
        return None
    hits = [i for i, d in enumerate(boxes) if box_contains_point(d.box, point)]
    if not hits:
        return None
    return min(hits, key=lambda i: box_area(boxes[i].box))


def _append_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), restval="")
        if new:
            writer.writeheader()
        writer.writerows(rows)


def load_frame(seq: Sequence, frame: int, condition: str, run_seed: int):
    image = read_image(seq.frame_files[frame])
    if condition == "night":
        image = simulate_night(image, frame_seed(run_seed, seq.name, frame), DEFAULT_NIGHT)
    return image


def enroll_crops(plan: RunPlan, sequences: dict[str, Sequence], detector) -> dict[str, list[np.ndarray]]:
    """Wycinki twarzy domowników do galerii — tak jak FaceService.extract_face (największa głowa z YOLO).
    Rejestracja zawsze na klatkach dziennych."""
    crops: dict[str, list[np.ndarray]] = {}
    for pid, candidates in plan.enroll_candidates.items():
        got: list[np.ndarray] = []
        for seq_name, frame, gt in candidates:
            if len(got) >= cfg.ENROLL_SAMPLES_PER_PERSON:
                break
            image = read_image(sequences[seq_name].frame_files[frame])
            _, heads = detector.detect(image)
            if not heads or not box_contains_point(heads[0].box, gt.eye_center or (-1, -1)):
                continue
            crop = crop_box(image, heads[0].box, cfg.FACE_CROP_MARGIN)
            if crop.size == 0 or min(crop.shape[:2]) < cfg.MIN_FACE_SIZE:
                continue
            got.append(crop.copy())
        crops[pid] = got
    return crops


def embed_gallery(person_crops: list[np.ndarray], embedder, use_augmentation: bool) -> np.ndarray | None:
    """Embeddingi oryginału i wariantów (FaceService.embed_variants); bez augmentacji tylko oryginały."""
    vectors = []
    for crop in person_crops:
        for variant, image in generate_variants(crop, augment=True):
            if not use_augmentation and variant != ORIGINAL:
                continue
            vec = embedder.embed(image)
            if vec is not None:
                vectors.append(vec)
    return np.stack(vectors) if vectors else None


# --------------------------------------------------------------------------------------------
# Główna pętla
# --------------------------------------------------------------------------------------------
class BenchmarkRunner:
    def __init__(self, sequences: dict[str, Sequence], yolo_models: dict[str, Path], face_models: list[str],
                 out_dir: Path, *, conditions: Iterable[str] = CONDITIONS, use_augmentation: bool = cfg.USE_AUGMENTATION,
                 log=say):
        self.sequences = sequences
        self.yolo_models = yolo_models
        self.face_models = face_models
        self.out_dir = out_dir
        self.raw_dir = out_dir / "raw"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.conditions = list(conditions)
        self.use_augmentation = use_augmentation
        self.log = log
        self._face_ctx: dict[str, FaceModelCtx] = {}

    # -- modele twarzy ładowane raz na cały benchmark --
    def _face_models(self) -> list[FaceModelCtx]:
        if not self._face_ctx:
            for name in self.face_models:
                self.log(f"  ładowanie modelu twarzy {name} ...")
                embedder = TimedFaceEmbedder(name, cfg.DEEPFACE_BACKEND)
                embedder.load()
                matcher = RecordingMatcher(cfg.face_threshold(name))
                ctx = FaceModelCtx(name, matcher.similarity_threshold, embedder, matcher, None)  # type: ignore[arg-type]
                ctx.pipeline = MonitoringPipeline(
                    _NoDetector(), embedder, matcher, lambda c=ctx: c.gallery,
                    min_face_size=cfg.MIN_FACE_SIZE, face_margin=cfg.FACE_CROP_MARGIN,
                    max_faces_per_frame=cfg.MAX_FACES_PER_FRAME,
                )
                self._face_ctx[name] = ctx
        return list(self._face_ctx.values())

    def run(self, plan: RunPlan, resume: bool = True) -> None:
        faces = self._face_models()
        (self.raw_dir / f"plan_run{plan.run}.json").write_text(json.dumps({
            "run": plan.run, "seed": plan.seed, "household": plan.household, "strangers": plan.strangers,
            "probe_passes": len(plan.probe_passes), "probe_frames": sum(len(f) for _, f in plan.probe_passes),
            "background_frames": len(plan.background),
        }, indent=2), encoding="utf-8")

        for yolo_name, yolo_path in self.yolo_models.items():
            tag = f"run{plan.run}_{yolo_name.replace('/', '-')}"
            done_flag = self.raw_dir / f"{tag}.done"
            if resume and done_flag.exists():
                self.log(f"[przebieg {plan.run}] {yolo_name}: już policzone — pomijam")
                continue
            for stale in self.raw_dir.glob(f"*_{tag}.csv"):
                stale.unlink()   # niedokończone dane z przerwanego przebiegu

            self.log(f"[przebieg {plan.run}] YOLO {yolo_name}")
            detector = TimedYoloDetector(str(yolo_path), confidence=cfg.YOLO_CONFIDENCE)
            detector.load()

            gallery_rows = self._build_galleries(plan, detector, faces, yolo_name)
            _append_csv(self.raw_dir / f"gallery_{tag}.csv", gallery_rows)

            for condition in self.conditions:
                t0 = time.perf_counter()
                det_rows, face_rows, event_rows = self._run_condition(plan, condition, detector, faces, yolo_name)
                _append_csv(self.raw_dir / f"detections_{tag}.csv", det_rows)
                _append_csv(self.raw_dir / f"faces_{tag}.csv", face_rows)
                _append_csv(self.raw_dir / f"events_{tag}.csv", event_rows)
                self.log(f"    {condition}: {len(det_rows)} klatek, {time.perf_counter() - t0:.0f} s")

            done_flag.write_text("ok", encoding="utf-8")
            del detector

    # -- rejestracja domowników: YOLO -> największa głowa -> warianty -> embeddingi (jak FaceService) --
    def _build_galleries(self, plan: RunPlan, detector: TimedYoloDetector, faces: list[FaceModelCtx],
                         yolo_name: str) -> list[dict]:
        crops = enroll_crops(plan, self.sequences, detector)
        rows = []
        for ctx in faces:
            ctx.gallery = {}
            for pid, person_crops in track(list(crops.items()), f"      galeria {ctx.name}"):
                vectors = embed_gallery(person_crops, ctx.embedder, self.use_augmentation)
                if vectors is not None:
                    ctx.gallery[pid] = vectors
                rows.append({"run": plan.run, "yolo": yolo_name, "face_model": ctx.name, "person_id": pid,
                             "photos": len(person_crops), "vectors": 0 if vectors is None else len(vectors)})
        return rows

    def _run_condition(self, plan: RunPlan, condition: str, detector: TimedYoloDetector,
                       faces: list[FaceModelCtx], yolo_name: str):
        household = set(plan.household)
        det_rows: list[dict] = []
        face_rows: list[dict] = []
        event_rows: list[dict] = []
        base = {"run": plan.run, "seed": plan.seed, "condition": condition, "yolo": yolo_name}

        frame_cache: dict[tuple[str, int], dict] = {}

        # Klatki tła (brak osób) — fałszywe detekcje
        for seq_name, frame in track(plan.background, f"      {condition}: puste klatki"):
            seq = self.sequences[seq_name]
            image = load_frame(seq, frame, condition, plan.seed)
            persons, heads = detector.detect(image)
            det_rows.append({**base, "kind": "background", "sequence": seq_name, "camera": seq.camera, "frame": frame,
                             "person_id": "", "household": "", "person_detected": "", "head_detected": "",
                             "head_min_side": "", "readable_size": "", "n_persons": len(persons), "n_heads": len(heads),
                             "false_heads": len(heads), "yolo_ms": round(detector.last_ms, 3)})

        for p, frames in track(plan.probe_passes, f"      {condition}: przejścia osób"):
            seq = self.sequences[p.sequence]
            is_household = p.person_id in household
            trackers = {ctx.name: IncidentEventTracker(
                seq.name, grace_seconds=cfg.GRACE_SECONDS, max_event_seconds=cfg.MAX_EVENT_SECONDS,
                min_suspicious_frames=cfg.PROFILE.min_suspicious_frames,
                min_unknown_frames=cfg.PROFILE.min_unknown_frames,
                known_override_ratio=cfg.PROFILE.known_override_ratio) for ctx in faces}
            reasons: dict[str, list] = {ctx.name: [] for ctx in faces}
            first_hit: dict[str, float | None] = {ctx.name: None for ctx in faces}
            counts: dict[str, dict[str, int]] = {ctx.name: {"known_ok": 0, "frames": 0} for ctx in faces}

            for frame in frames:
                gt = next((f for f in seq.gt.get(frame, []) if f.person_id == p.person_id), None)
                point = gt.eye_center if gt else None
                all_points = [f.eye_center for f in seq.gt.get(frame, []) if f.eye_center]
                key = (seq.name, frame)
                if key not in frame_cache:
                    # klatka liczona raz, nawet gdy jest w kilku przejściach (tłum)
                    image = load_frame(seq, frame, condition, plan.seed)
                    persons, heads = detector.detect(image)
                    entry = {"persons": persons, "heads": heads, "yolo_ms": detector.last_ms, "faces": {}}
                    for ctx in faces:
                        ctx.embedder.reset_timer()
                        ctx.matcher.records = []
                        results = ctx.pipeline._recognize_faces(image, heads)   # dokładnie kod aplikacji
                        raw_iter = iter(ctx.matcher.records)
                        raw = [next(raw_iter) if r.status in (FaceStatus.KNOWN, FaceStatus.UNKNOWN) else (None, None)
                               for r in results]
                        entry["faces"][ctx.name] = (results, raw, ctx.embedder.elapsed_ms, ctx.embedder.calls)
                    entry["crop_side"] = {}
                    for i, h in enumerate(heads):
                        c = crop_box(image, h.box, cfg.FACE_CROP_MARGIN)
                        entry["crop_side"][i] = int(min(c.shape[:2])) if c.size else 0
                    frame_cache[key] = entry
                entry = frame_cache[key]
                persons, heads, yolo_ms = entry["persons"], entry["heads"], entry["yolo_ms"]
                head_idx = _target_box(heads, point)
                person_idx = _target_box(persons, point)
                head_min_side = None
                if head_idx is not None:
                    head_min_side = entry["crop_side"][head_idx]
                # fałszywa głowa = ramka, w której nie ma oczu żadnej osoby z ground truth
                false_heads = sum(1 for h in heads if not any(box_contains_point(h.box, pt) for pt in all_points))
                det_rows.append({**base, "kind": "probe", "sequence": seq.name, "camera": seq.camera, "frame": frame,
                                 "person_id": p.person_id, "household": int(is_household),
                                 "persons_in_frame": len(seq.gt.get(frame, [])),
                                 "person_detected": int(person_idx is not None), "head_detected": int(head_idx is not None),
                                 "head_min_side": head_min_side if head_min_side is not None else "",
                                 "readable_size": int(head_min_side is not None and head_min_side >= cfg.MIN_FACE_SIZE),
                                 "n_persons": len(persons), "n_heads": len(heads), "false_heads": false_heads,
                                 "yolo_ms": round(yolo_ms, 3)})

                timestamp = frame / cfg.FPS_DATASET
                for ctx in faces:
                    results, raw, embed_ms, embed_calls = entry["faces"][ctx.name]
                    subjects = group_subjects(persons, results)
                    analysis = FrameAnalysis(seq.name, timestamp, True, True, subjects, compute_verdict(True, subjects))
                    # Decyzja dla TEJ osoby: tracker przejścia widzi tylko jej sylwetkę/głowę
                    # (w tłumie inne osoby mają własne przejścia).
                    own = [sb for sb in subjects
                           if (head_idx is not None and any(f.box == heads[head_idx].box for f in sb.faces))
                           or (head_idx is None and person_idx is not None and sb.person is not None
                               and sb.person.box == persons[person_idx].box)]
                    own_analysis = FrameAnalysis(seq.name, timestamp, True, True, own, compute_verdict(True, own))
                    upd = trackers[ctx.name].update(own_analysis)
                    if upd.summary is not None:
                        reasons[ctx.name].append(upd.summary)

                    if head_idx is None:
                        status, name, dist, raw_name, raw_dist = "missed", "", "", "", ""
                    else:
                        r = results[head_idx]
                        status = r.status.value
                        name = r.name or ""
                        dist = "" if r.distance is None else round(r.distance, 5)
                        raw_name = raw[head_idx][0] or ""
                        raw_dist = "" if raw[head_idx][1] is None else round(raw[head_idx][1], 5)
                    correct_known = int(status == "known" and name == p.person_id)
                    counts[ctx.name]["frames"] += 1
                    if correct_known:
                        counts[ctx.name]["known_ok"] += 1
                        if first_hit[ctx.name] is None:
                            first_hit[ctx.name] = (frame - p.frames[0]) / cfg.FPS_DATASET
                    face_rows.append({**base, "face_model": ctx.name, "threshold": round(ctx.threshold, 4),
                                      "sequence": seq.name, "camera": seq.camera, "frame": frame, "pass": p.key,
                                      "person_id": p.person_id, "household": int(is_household), "status": status,
                                      "pred_name": name, "distance": dist, "raw_name": raw_name, "raw_distance": raw_dist,
                                      "correct_known": correct_known, "verdict": analysis.verdict.value,
                                      "yolo_ms": round(yolo_ms, 3), "embed_ms": round(embed_ms, 3),
                                      "embed_calls": embed_calls})

            for ctx in faces:
                final = trackers[ctx.name].flush()
                if final is not None:
                    reasons[ctx.name].append(final)
                summaries = reasons[ctx.name]
                reported = [s for s in summaries if s.should_report]
                reason = reported[0].reason.value if reported else ""
                alarm = int(bool(reported))
                event_rows.append({**base, "face_model": ctx.name, "pass": p.key, "sequence": seq.name,
                                   "camera": seq.camera, "person_id": p.person_id, "household": int(is_household),
                                   "frames": len(frames), "alarm": alarm, "reason": reason,
                                   "correct": int(alarm == (0 if is_household else 1)),
                                   "known_frames_ok": counts[ctx.name]["known_ok"],
                                   "unknown_frames": sum(s.unknown_frames for s in summaries),
                                   "suspicious_frames": sum(s.suspicious_frames for s in summaries),
                                   "first_recognition_s": "" if first_hit[ctx.name] is None else round(first_hit[ctx.name], 3)})
        return det_rows, face_rows, event_rows
