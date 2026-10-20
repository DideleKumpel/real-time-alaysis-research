"""Przeniesienie indeksu MP4 (moov) przed dane — odtwarzanie strumieniowe na telefonie bez zmiany obrazu."""

import cv2
import numpy as np

from app.utils.mp4_faststart import faststart_in_place, is_faststart


def _write_clip(path, frames=12):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(frames):
        writer.write(np.full((48, 64, 3), i * 20, np.uint8))
    writer.release()


def _read_frames(path):
    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    return frames


def test_moov_moved_before_mdat_without_changing_frames(tmp_path):
    clip = tmp_path / "clip.mp4"
    _write_clip(clip)
    before = _read_frames(clip)
    assert not is_faststart(clip)  # OpenCV zapisuje indeks na końcu

    assert faststart_in_place(clip)

    assert is_faststart(clip)
    after = _read_frames(clip)
    assert len(after) == len(before) == 12
    assert all(np.array_equal(a, b) for a, b in zip(before, after))
    assert not faststart_in_place(clip)  # drugi raz bez zmian
    assert not list(tmp_path.glob("*.part"))
