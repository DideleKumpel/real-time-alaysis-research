"""Odtwarzacz nagrań wbudowany w aplikację (OpenCV + Pillow) — zamiast zewnętrznego odtwarzacza Windows.

Nagrania z kamer nie mają dźwięku, więc wystarczy dekodowanie klatek przez OpenCV i wyświetlanie ich w oknie.
"""

from __future__ import annotations

import time
import tkinter as tk

import customtkinter as ctk
import cv2
from PIL import Image, ImageOps, ImageTk

from app.views.components import COLORS, button, font
from app.views.theme import icon

BACKGROUND = (11, 18, 32)  # COLORS["panel_alt"]


def _clock(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 60}:{seconds % 60:02d}"


class VideoPlayer(ctk.CTkFrame):
    """Ekran z nagraniem + pasek: odtwórz/pauza, przewijanie suwakiem, czas."""

    def __init__(self, parent, path: str, size: tuple[int, int] = (640, 384), autoplay: bool = True):
        super().__init__(parent, fg_color=COLORS["panel_alt"], corner_radius=12)
        self._capture = cv2.VideoCapture(path)
        self._fps = self._capture.get(cv2.CAP_PROP_FPS) or 25.0
        if not 1 <= self._fps <= 120:
            self._fps = 25.0
        self._frames = max(1, int(self._capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        self._position = 0
        self._playing = False
        self._job: str | None = None
        self._next_due = 0.0

        # Rozmiar ekranu w pikselach po skalowaniu DPI (zwykła etykieta tk nie skaluje się sama).
        scaling = ctk.ScalingTracker.get_widget_scaling(self)
        self._size = (round(size[0] * scaling), round(size[1] * scaling))
        self._photo = ImageTk.PhotoImage(Image.new("RGB", self._size, BACKGROUND))
        self._screen = tk.Label(self, image=self._photo, bg=COLORS["panel_alt"], bd=0, highlightthickness=0, cursor="hand2")
        self._screen.grid(row=0, column=0, columnspan=3, padx=10, pady=(10, 6))
        self._screen.bind("<Button-1>", lambda _e: self.toggle())

        self._play_button = button(self, "", self.toggle, "secondary", "play", width=44, height=34)
        self._play_button.grid(row=1, column=0, padx=(10, 6), pady=(0, 10))
        self._slider = ctk.CTkSlider(self, from_=0, to=max(1, self._frames - 1), command=self._seek)
        self._slider.set(0)
        self._slider.grid(row=1, column=1, sticky="ew", pady=(0, 10))
        self._time = ctk.CTkLabel(self, text="", text_color=COLORS["subtle"], font=font(12), width=90)
        self._time.grid(row=1, column=2, padx=(6, 10), pady=(0, 10))
        self.grid_columnconfigure(1, weight=1)

        self.bind("<Destroy>", self._on_destroy, add="+")

        if not self._capture.isOpened():
            self._time.configure(text="błąd pliku")
            self._play_button.configure(state="disabled")
            return
        self._show_next()
        if autoplay:
            self.play()

    # --- sterowanie ------------------------------------------------------------------

    def play(self) -> None:
        if self._playing:
            return
        if self._position >= self._frames - 1:  # po końcu — od początku
            self._seek(0)
        self._playing = True
        self._play_button.configure(image=icon("pause", 18, COLORS["text"]))
        self._next_due = time.perf_counter()
        self._schedule(0)

    def pause(self) -> None:
        self._playing = False
        self._play_button.configure(image=icon("play", 18, COLORS["text"]))
        self._cancel()

    def toggle(self) -> None:
        self.pause() if self._playing else self.play()

    def close(self) -> None:
        self._playing = False
        self._cancel()
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    # --- odtwarzanie -----------------------------------------------------------------

    def _schedule(self, delay_ms: int) -> None:
        self._cancel()
        self._job = self.after(max(1, delay_ms), self._tick)

    def _cancel(self) -> None:
        if self._job is not None:
            try:
                self.after_cancel(self._job)
            except tk.TclError:
                pass
            self._job = None

    def _tick(self) -> None:
        self._job = None
        if not self._playing:
            return
        if not self._show_next():
            self.pause()  # koniec nagrania
            return
        # Stałe tempo niezależnie od czasu dekodowania; przy opóźnieniu nie kumulujemy zaległości.
        self._next_due = max(self._next_due + 1 / self._fps, time.perf_counter())
        self._schedule(round((self._next_due - time.perf_counter()) * 1000))

    def _show_next(self) -> bool:
        if self._capture is None:
            return False
        ok, frame = self._capture.read()
        if not ok:
            return False
        self._position = int(self._capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        self._photo.paste(ImageOps.pad(image, self._size, color=BACKGROUND))
        self._slider.set(self._position)
        self._time.configure(text=f"{_clock(self._position / self._fps)} / {_clock(self._frames / self._fps)}")
        return True

    def _seek(self, value: float) -> None:
        if self._capture is None:
            return
        self._capture.set(cv2.CAP_PROP_POS_FRAMES, int(value))
        self._show_next()
        self._next_due = time.perf_counter()

    def _on_destroy(self, event) -> None:
        if event.widget is self:
            self.close()
