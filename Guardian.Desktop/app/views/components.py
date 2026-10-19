"""Wspólne elementy interfejsu: kolory, nagłówki, konwersja klatek, zadania w tle."""

from __future__ import annotations

import threading
from typing import Any, Callable

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image, ImageOps

from ai.types import Verdict
from core.logger import get_logger

logger = get_logger(__name__)

COLORS = {
    "bg": "#0f172a",
    "panel": "#111827",
    "panel_alt": "#0b1220",
    "text": "#f8fafc",
    "muted": "#cbd5e1",
    "subtle": "#94a3b8",
    "ok": "#22c55e",
    "ok_text": "#a7f3d0",
    "warn": "#fbbf24",
    "danger": "#ef4444",
    "danger_text": "#fca5a5",
    "primary": "#2563eb",
    "primary_hover": "#1d4ed8",
    "neutral": "#475569",
    "neutral_hover": "#334155",
}

VERDICT_STYLE = {
    Verdict.IDLE: ("BRAK RUCHU", "#4ade80"),
    Verdict.MOTION: ("RUCH — BRAK OSÓB", "#a3e635"),
    Verdict.KNOWN: ("DOMOWNIK", "#22c55e"),
    Verdict.UNKNOWN: ("OBCA OSOBA", "#ef4444"),
    Verdict.NO_FACE: ("OSOBA BEZ TWARZY", "#fbbf24"),
}


def frame_to_ctk_image(frame_bgr: np.ndarray, size: tuple[int, int]) -> ctk.CTkImage:
    """Konwertuje klatkę BGR na CTkImage z zachowaniem proporcji (letterbox)."""
    if frame_bgr.ndim == 2:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image = ImageOps.pad(Image.fromarray(rgb), size, color=(11, 18, 32))
    return ctk.CTkImage(light_image=image, dark_image=image, size=size)


def clear_label_image(label: ctk.CTkLabel, text: str = "") -> None:
    """Usuwa obraz z CTkLabel (samo `configure(image=None)` zostawia stary obraz w tkinterze)."""
    label.configure(image=None, text=text)
    try:
        label._label.configure(image="")
    except Exception:
        pass


def image_file_to_ctk_image(path: str | None, size: tuple[int, int]) -> ctk.CTkImage | None:
    if not path:
        return None
    try:
        with Image.open(path) as source:
            image = ImageOps.pad(source.convert("RGB"), size, color=(11, 18, 32))
    except OSError:
        return None
    return ctk.CTkImage(light_image=image, dark_image=image, size=size)


class PageView(ctk.CTkFrame):
    """Bazowy ekran: `refresh()` przy wejściu, `tick()` cyklicznie, gdy ekran jest widoczny."""

    tick_interval_ms: int | None = None

    def __init__(self, parent):
        super().__init__(parent, fg_color=COLORS["bg"])
        self._visible = False
        self._tick_job = None

    def on_show(self) -> None:
        self._visible = True
        self.refresh()
        self._schedule_tick()

    def on_hide(self) -> None:
        self._visible = False
        if self._tick_job is not None:
            self.after_cancel(self._tick_job)
            self._tick_job = None

    @property
    def visible(self) -> bool:
        return self._visible

    def refresh(self) -> None:
        pass

    def tick(self) -> None:
        pass

    def _schedule_tick(self) -> None:
        if self.tick_interval_ms and self._visible:
            self._tick_job = self.after(self.tick_interval_ms, self._run_tick)

    def _run_tick(self) -> None:
        self._tick_job = None
        if not self._visible:
            return
        try:
            self.tick()
        except Exception:
            logger.exception("Błąd odświeżania widoku %s", type(self).__name__)
        self._schedule_tick()


def build_header(parent, title: str, subtitle: str | None = None, row: int = 0) -> ctk.CTkFrame:
    header = ctk.CTkFrame(parent, fg_color=COLORS["panel"], corner_radius=16)
    header.grid(row=row, column=0, sticky="ew", padx=20, pady=(20, 10))
    header.grid_columnconfigure(0, weight=1)
    ctk.CTkLabel(header, text=title, font=ctk.CTkFont(size=26, weight="bold"), text_color=COLORS["text"]).grid(
        row=0, column=0, padx=20, pady=(18, 4 if subtitle else 18), sticky="w"
    )
    if subtitle:
        header.subtitle_label = ctk.CTkLabel(header, text=subtitle, text_color=COLORS["muted"])
        header.subtitle_label.grid(row=1, column=0, padx=20, pady=(0, 18), sticky="w")
    return header


def build_back_footer(parent, on_back: Callable[[], None], row: int) -> ctk.CTkFrame:
    footer = ctk.CTkFrame(parent, fg_color=COLORS["panel"], corner_radius=12)
    footer.grid(row=row, column=0, sticky="ew", padx=20, pady=(8, 20))
    footer.grid_columnconfigure(0, weight=1)
    ctk.CTkButton(
        footer,
        text="Wróć do panelu",
        command=on_back,
        width=220,
        height=38,
        fg_color=COLORS["neutral"],
        hover_color=COLORS["neutral_hover"],
    ).grid(row=0, column=0, padx=20, pady=14)
    return footer


def action_button(parent, text: str, command, color: str = COLORS["primary"], width: int = 110, **kwargs) -> ctk.CTkButton:
    return ctk.CTkButton(parent, text=text, command=command, width=width, height=30, fg_color=color, hover_color=color, **kwargs)


def run_in_background(widget, task: Callable[[], Any], on_done: Callable[[Any, Exception | None], None]) -> None:
    """Wykonuje `task` w osobnym wątku, a `on_done(wynik, błąd)` w wątku UI."""
    result: dict[str, Any] = {}

    def worker():
        try:
            result["value"] = task()
        except Exception as exc:  # przekazywany do on_done
            result["error"] = exc

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()

    def poll():
        if thread.is_alive():
            widget.after(100, poll)
        else:
            on_done(result.get("value"), result.get("error"))

    widget.after(100, poll)
