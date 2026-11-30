"""Ilustracje do prezentacji: co „widzi” pipeline na klatce ChokePoint.

Dla każdego przykładu (domownik i obcy, dzień i noc) zapisuje:
  *_1_detekcja.png   — klatka z ramkami YOLO (osoba / głowa + pewność),
  *_2_wycinek.png    — wycinek głowy, który trafia do DeepFace (z marginesem jak w aplikacji),
  *_3_embedding.png  — wektor cech (embedding) jako mapa + odległości do domowników z progiem,
  *_panel.png        — wszystko na jednym slajdzie.

    python visualize.py                       # model domyślny aplikacji, 4 przykłady × dzień/noc
    python visualize.py --yolo yolov8m --face-model Facenet --examples 6
    python visualize.py --sequence P1E_S3_C2 --frame 1520
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

import bench_config as cfg  # noqa: E402
from chokepoint import build_passes, discover, read_image  # noqa: E402
from night import DEFAULT_NIGHT, frame_seed, simulate_night  # noqa: E402
from report import INK, INK2, SERIES, SURFACE, plt  # noqa: E402

from ai.face_embedder import FaceEmbedder  # noqa: E402
from ai.face_matcher import FaceMatcher  # noqa: E402
from ai.pipeline import MonitoringPipeline  # noqa: E402
from ai.types import FaceStatus, box_contains_point, compute_verdict, crop_box, group_subjects  # noqa: E402
from ai.yolo_detector import YoloDetector  # noqa: E402

PERSON_BGR = (214, 120, 42)    # #2a78d6
HEAD_BGR = (52, 104, 235)      # #eb6834
STATUS_PL = {"known": "DOMOWNIK", "unknown": "OBCY", "unreadable": "NIECZYTELNA"}
STATUS_BGR = {"known": (0, 131, 0), "unknown": (72, 73, 227), "unreadable": (0, 161, 237)}
DIVERGING = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#eb6834"])


def draw_detections(frame, persons, faces, gt_point=None):
    img = frame.copy()
    for d in persons:
        x1, y1, x2, y2 = d.box
        cv2.rectangle(img, (x1, y1), (x2, y2), PERSON_BGR, 2)
        _label(img, f"osoba {d.confidence:.2f}", (x1, y1), PERSON_BGR)
    for f in faces:
        x1, y1, x2, y2 = f.box
        color = STATUS_BGR[f.status.value]
        cv2.rectangle(img, (x1, y1), (x2, y2), HEAD_BGR, 2)
        text = f"glowa {f.confidence:.2f}"
        _label(img, text, (x1, y1), HEAD_BGR)
        verdict = STATUS_PL[f.status.value] + (f" {f.name}" if f.name else "")
        if f.distance is not None:
            verdict += f" d={f.distance:.2f}"
        _label(img, verdict, (x1, y2 + 18), color)
    if gt_point:
        cv2.circle(img, (int(gt_point[0]), int(gt_point[1])), 3, (0, 255, 0), -1)
    return img


def _label(img, text, org, color):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    x, y = org
    y = max(h + 4, y)
    cv2.rectangle(img, (x, y - h - 6), (x + w + 6, y), color, -1)
    cv2.putText(img, text, (x + 3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)


def save_png(path: Path, img):
    ok, enc = cv2.imencode(".png", img)
    enc.tofile(str(path))


def embedding_grid(vec: np.ndarray) -> np.ndarray:
    n = len(vec)
    cols = 32 if n >= 256 else 16
    rows = int(np.ceil(n / cols))
    pad = np.full(rows * cols, np.nan)
    pad[:n] = vec / (np.abs(vec).max() or 1)
    return pad.reshape(rows, cols)


def embedding_figure(crop, vec, distances, threshold, result, model_name, ref_crop=None, frame_img=None, caption=""):
    """distances: lista (osoba, odległość) posortowana rosnąco."""
    has_frame = frame_img is not None
    ncols = 4 if has_frame else 3
    widths = ([3.4] if has_frame else []) + [1, 1.5, 1.8]
    fig, axes = plt.subplots(1, ncols, figsize=(sum(widths) * 2.6, 3.6), gridspec_kw={"width_ratios": widths})
    i = 0
    if has_frame:
        axes[0].imshow(cv2.cvtColor(frame_img, cv2.COLOR_BGR2RGB))
        axes[0].set_title("1. YOLO: osoba i głowa")
        axes[0].axis("off")
        i = 1
    ax = axes[i]
    ax.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    ax.set_title(f"2. wycinek {crop.shape[1]}×{crop.shape[0]} px")
    ax.axis("off")
    if ref_crop is not None:
        inset = ax.inset_axes([0.62, 0.0, 0.38, 0.38])
        inset.imshow(cv2.cvtColor(ref_crop, cv2.COLOR_BGR2RGB))
        inset.set_xticks([]); inset.set_yticks([])
        inset.set_title("galeria", fontsize=7, color=INK2)

    ax = axes[i + 1]
    ax.grid(False)
    if vec is not None:
        ax.imshow(embedding_grid(vec), cmap=DIVERGING, vmin=-1, vmax=1, aspect="auto")
        ax.set_title(f"3. embedding {model_name} ({len(vec)} liczb)")
    else:
        ax.text(0.5, 0.5, "brak embeddingu", ha="center", va="center", color=INK2)
        ax.set_title("3. embedding")
    ax.set_xticks([]); ax.set_yticks([])

    ax = axes[i + 2]
    top = distances[:8]
    if top:
        names = [n for n, _ in top][::-1]
        vals = [d for _, d in top][::-1]
        colors = [SERIES[2] if d <= threshold else SERIES[1] for d in vals]
        ax.barh(names, vals, color=colors, height=0.65)
        ax.axvline(threshold, color=INK, ls="--", lw=1.4)
        ax.text(threshold, len(names) - 0.4, f" próg {threshold:.2f}", color=INK, fontsize=8, va="bottom")
        ax.set_xlim(0, max(1.0, max(vals) * 1.1))
    ax.set_xlabel("odległość kosinusowa (mniej = podobniej)")
    status = STATUS_PL[result.status.value] + (f": {result.name}" if result.name else "")
    ax.set_title(f"4. porównanie z domownikami → {status}")
    ax.grid(axis="y", visible=False)
    if caption:
        fig.suptitle(caption, color=INK2, fontsize=10)
    fig.tight_layout()
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=cfg.DATASET_DIR)
    ap.add_argument("--yolo", default=cfg.DEFAULT_YOLO)
    ap.add_argument("--night-yolo", default="auto",
                    help="model dla klatek nocnych: auto = wersja -night modelu dziennego, brak = ten sam co w dzień, albo nazwa")
    ap.add_argument("--face-model", default=cfg.DEFAULT_FACE_MODEL)
    ap.add_argument("--examples", type=int, default=4, help="liczba przykładów (połowa domownicy, połowa obcy)")
    ap.add_argument("--scenario", choices=list(cfg.SCENARIOS), default=cfg.DEFAULT_SCENARIO)
    ap.add_argument("--sequence", default=None)
    ap.add_argument("--frame", type=int, default=None)
    ap.add_argument("--conditions", nargs="+", default=["day", "night"], choices=["day", "night"])
    ap.add_argument("--out", type=Path, default=cfg.RESULTS_DIR / "screenshots")
    args = ap.parse_args()

    from runner import embed_gallery, enroll_crops, make_plan, scenario_sequences
    scenario = cfg.SCENARIOS[args.scenario]

    yolo_all = cfg.available_yolo_models()
    night_yolo = cfg.resolve_night_yolo(args.yolo, args.night_yolo, yolo_all)
    detector = YoloDetector(str(yolo_all[args.yolo]), **cfg.detector_kwargs(yolo_all[night_yolo] if night_yolo else None))
    detector.load()
    embedder = FaceEmbedder(args.face_model, cfg.DEEPFACE_BACKEND)
    embedder.load()
    threshold = cfg.face_threshold(args.face_model)

    sequences, _ = discover(args.dataset)
    plan = make_plan(sequences, 1, cfg.BASE_SEED + 1, cfg.FRAME_STEP, cfg.HOUSEHOLD_SIZE, None, scenario)
    crops = enroll_crops(plan, sequences, detector)
    gallery = {}
    for pid, c in crops.items():
        vec = embed_gallery(c, embedder, cfg.USE_AUGMENTATION)
        if vec is not None:
            gallery[pid] = vec
    pipeline = MonitoringPipeline(detector, embedder, FaceMatcher(threshold), lambda: gallery,
                                  min_face_size=cfg.MIN_FACE_SIZE, face_margin=cfg.FACE_CROP_MARGIN,
                                  max_faces_per_frame=cfg.MAX_FACES_PER_FRAME)
    single = FaceMatcher(float("inf"))

    # wybór klatek: z każdego przejścia klatka z największym rozstawem oczu (najlepiej widoczna twarz)
    pick_person: dict[tuple[str, int], str] = {}
    if args.sequence:
        picks = [(args.sequence, args.frame or max(sequences[args.sequence].gt,
                                                  key=lambda n: sequences[args.sequence].gt[n][0].eye_distance))]
    else:
        rng = np.random.default_rng(cfg.BASE_SEED)
        hh, st = [], []
        for s in scenario_sequences(sequences, scenario, "probe"):
            for p in build_passes(s, cfg.PASS_GAP_FRAMES):
                best = max(p.frames, key=lambda n: next(f.eye_distance for f in s.gt[n] if f.person_id == p.person_id))
                (hh if p.person_id in plan.household else st).append((s.name, best))
                pick_person[(s.name, best)] = p.person_id
        k = max(1, args.examples // 2)
        picks = [hh[i] for i in rng.choice(len(hh), min(k, len(hh)), replace=False)] + \
                [st[i] for i in rng.choice(len(st), min(k, len(st)), replace=False)]

    pair = args.yolo.replace("/", "-") + (f"+{night_yolo.replace('/', '-')}" if night_yolo else "")
    out = args.out / f"{args.scenario}_{pair}_{args.face_model}"
    out.mkdir(parents=True, exist_ok=True)
    for seq_name, n in picks:
        seq = sequences[seq_name]
        gt = seq.gt.get(n, [None])[0]
        if pick_person.get((seq_name, n)):
            gt = next((f for f in seq.gt[n] if f.person_id == pick_person[(seq_name, n)]), gt)
        for cond in args.conditions:
            frame = read_image(seq.frame_files[n])
            if cond == "night":
                frame = simulate_night(frame, frame_seed(cfg.BASE_SEED + 1, seq.name, n), DEFAULT_NIGHT)
            persons, heads = detector.detect(frame)
            used_yolo = night_yolo if detector.last_mode == "night" else args.yolo
            results = pipeline._recognize_faces(frame, heads)
            subjects = group_subjects(persons, results)
            verdict = compute_verdict(True, subjects)
            point = gt.eye_center if gt else None
            idx = next((i for i, h in enumerate(heads) if point and box_contains_point(h.box, point)), None)
            stem = f"{seq_name}_{n:08d}_{cond}"
            role = "domownik" if gt and gt.person_id in plan.household else "obcy"
            det_img = draw_detections(frame, persons, results, point)
            cv2.putText(det_img, f"{seq_name} kl.{n} | {role} {gt.person_id if gt else ''} | werdykt: {verdict.value}",
                        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            save_png(out / f"{stem}_1_detekcja.png", det_img)
            if idx is None:
                print(f"{stem}: YOLO nie wykrył głowy tej osoby — zapisano tylko detekcję")
                continue
            crop = crop_box(frame, heads[idx].box, cfg.FACE_CROP_MARGIN).copy()
            big = cv2.resize(crop, (crop.shape[1] * 3, crop.shape[0] * 3), interpolation=cv2.INTER_NEAREST)
            save_png(out / f"{stem}_2_wycinek.png", big)
            vec = embedder.embed(crop) if results[idx].status is not FaceStatus.UNREADABLE else None
            distances = []
            if vec is not None:
                distances = sorted(((pid, single.match(vec, {pid: g})[1]) for pid, g in gallery.items()), key=lambda x: x[1])
            ref = crops.get(distances[0][0], [None])[0] if distances else None
            caption = (f"{seq_name}, klatka {n}, {'noc (symulacja)' if cond == 'night' else 'dzień'} · prawdziwa osoba: "
                       f"{gt.person_id if gt else '?'} ({role}) · YOLO {used_yolo} + {args.face_model}")
            fig = embedding_figure(crop, vec, distances, threshold, results[idx], args.face_model, ref, caption=caption)
            fig.savefig(out / f"{stem}_3_embedding.png", dpi=170)
            plt.close(fig)
            fig = embedding_figure(crop, vec, distances, threshold, results[idx], args.face_model, ref,
                                   frame_img=det_img, caption=caption)
            fig.savefig(out / f"{stem}_panel.png", dpi=170)
            plt.close(fig)
            print(f"{stem}: {role} {gt.person_id if gt else ''} → {results[idx].status.value} "
                  f"{results[idx].name or ''} (d={results[idx].distance})")
    print(f"\nZapisano w: {out}")


if __name__ == "__main__":
    main()
