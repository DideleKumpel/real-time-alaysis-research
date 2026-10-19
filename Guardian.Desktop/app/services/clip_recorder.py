from __future__ import annotations

import sys
import threading
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from core.logger import get_logger

logger = get_logger(__name__)


class ClipRecorder:
    """Nagrywa klipy z jednej kamery razem z buforem klatek sprzed zdarzenia.

    - `push()` woła wątek przechwytywania dla każdej klatki (surowej, bez adnotacji).
      Poza nagrywaniem klatki trafiają do bufora (JPEG, żeby oszczędzać pamięć).
    - `start()` / `stop()` woła wątek analizy. Plik jest otwierany przy najbliższej
      klatce, a FPS nagrania jest mierzony z rzeczywistego tempa kamery.
    """

    # (backend, kodek): H.264 (odtwarzalny wszędzie, także na telefonie) z fallbackiem na MPEG-4.
    # Na Windows H.264 zapewnia Media Foundation — FFMPEG z opencv-python nie ma kodera openh264.
    WRITER_CANDIDATES = (
        ((cv2.CAP_MSMF, "avc1"),) if sys.platform.startswith("win") else ()
    ) + ((cv2.CAP_ANY, "avc1"), (cv2.CAP_ANY, "mp4v"))
    _working_writer: tuple[int, str] | None = None
    _writer_lock = threading.Lock()

    def __init__(
        self,
        output_dir: str | Path,
        pre_event_seconds: float = 3.0,
        fallback_fps: float = 15.0,
        jpeg_quality: int = 90,
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.pre_event_seconds = pre_event_seconds
        self.fallback_fps = fallback_fps
        self.jpeg_quality = jpeg_quality

        self._lock = threading.Lock()
        self._buffer: deque[tuple[float, np.ndarray]] = deque()
        self._frame_times: deque[float] = deque(maxlen=60)
        self._writer: cv2.VideoWriter | None = None
        self._path: Path | None = None
        self._pending_path: Path | None = None

    @property
    def is_recording(self) -> bool:
        return self._pending_path is not None or self._writer is not None

    @property
    def measured_fps(self) -> float:
        times = list(self._frame_times)
        if len(times) < 2 or times[-1] <= times[0]:
            return self.fallback_fps
        return float(np.clip((len(times) - 1) / (times[-1] - times[0]), 1.0, 60.0))

    def push(self, frame: np.ndarray, timestamp: float) -> None:
        with self._lock:
            self._frame_times.append(timestamp)

            if self._pending_path is not None:
                self._open_writer(frame)

            if self._writer is not None:
                self._writer.write(frame)
                return

            ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
            if ok:
                self._buffer.append((timestamp, encoded))
            while self._buffer and timestamp - self._buffer[0][0] > self.pre_event_seconds:
                self._buffer.popleft()

    def start(self, file_stem: str) -> Path:
        with self._lock:
            if self._pending_path is not None:
                return self._pending_path
            if self._path is not None:
                return self._path
            self._pending_path = self.output_dir / f"{file_stem}.mp4"
            return self._pending_path

    def stop(self, keep: bool = True) -> Path | None:
        """Kończy nagranie. Zwraca ścieżkę pliku albo None (brak nagrania lub `keep=False`)."""
        with self._lock:
            writer, path = self._writer, self._path
            self._writer = self._path = self._pending_path = None

        if writer is None or path is None:
            return None

        writer.release()
        if not keep:
            path.unlink(missing_ok=True)
            logger.info("Odrzucono nagranie %s", path.name)
            return None

        logger.info("Zapisano nagranie %s", path.name)
        return path

    def close(self) -> None:
        self.stop(keep=True)

    def _open_writer(self, frame: np.ndarray) -> None:
        path, self._pending_path = self._pending_path, None
        height, width = frame.shape[:2]
        fps = self.measured_fps

        writer = self._create_writer(path, fps, (width, height))
        if writer is None:
            logger.error("Nie udało się otworzyć zapisu wideo %s", path)
            return

        for _, encoded in self._buffer:
            buffered = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if buffered is not None and buffered.shape[:2] == (height, width):
                writer.write(buffered)
        self._buffer.clear()

        self._writer, self._path = writer, path
        logger.info("Start nagrania %s (%.1f FPS)", path.name, fps)

    @classmethod
    def _create_writer(cls, path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter | None:
        with cls._writer_lock:
            candidates = [cls._working_writer] if cls._working_writer else list(cls.WRITER_CANDIDATES)
            for backend, fourcc in candidates:
                writer = cv2.VideoWriter(str(path), backend, cv2.VideoWriter_fourcc(*fourcc), fps, size)
                if writer.isOpened():
                    cls._working_writer = (backend, fourcc)
                    return writer
                writer.release()
        return None
