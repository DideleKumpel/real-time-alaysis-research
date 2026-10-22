"""Wspólne elementy interfejsu: nagłówki, przyciski, karty, konwersja klatek, zadania w tle.

Kolory, fonty i ikony: `theme.py` (wspólne z aplikacją mobilną)."""

from __future__ import annotations

import threading
from typing import Any, Callable

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image, ImageOps

from ai.types import Verdict
from app.views.theme import COLORS, icon, logo
from core.logger import get_logger

logger = get_logger(__name__)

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


# Warianty przycisków jak w aplikacji mobilnej (Styles.xaml): główny, drugorzędny, ostrzegawczy, alarm, link.
BUTTON_VARIANTS = {
    "primary": {"fg_color": COLORS["primary"], "hover_color": COLORS["primary_hover"], "text_color": "#ffffff",
                "border_width": 0},
    "secondary": {"fg_color": COLORS["raised"], "hover_color": COLORS["stroke_strong"], "text_color": COLORS["text"],
                  "border_width": 1, "border_color": COLORS["stroke_strong"]},
    "danger": {"fg_color": COLORS["danger"], "hover_color": COLORS["danger_hover"], "text_color": "#ffffff",
               "border_width": 0},
    "alert": {"fg_color": COLORS["alert"], "hover_color": COLORS["alert_hover"], "text_color": "#ffffff",
              "border_width": 0},
    "link": {"fg_color": "transparent", "hover_color": COLORS["raised"], "text_color": COLORS["primary_text"],
             "border_width": 0},
    "danger_link": {"fg_color": "transparent", "hover_color": COLORS["danger_soft"], "text_color": COLORS["danger_text"],
                    "border_width": 0},
}

# Dawne wywołania podają kolor — mapujemy go na wariant, żeby wszystkie ekrany miały te same przyciski.
_COLOR_VARIANTS = {
    COLORS["primary"]: "primary",
    COLORS["neutral"]: "secondary",
    COLORS["danger"]: "danger",
    "#16a34a": "primary",
    "#ea580c": "alert",
}

_ICON_COLORS = {"primary": "#ffffff", "danger": "#ffffff", "alert": "#ffffff", "secondary": COLORS["text"],
                "link": COLORS["primary_text"], "danger_link": COLORS["danger_text"]}


def font(size: int = 14, bold: bool = False) -> ctk.CTkFont:
    return ctk.CTkFont(size=size, weight="bold" if bold else "normal")


def button(parent, text: str, command, variant: str = "primary", icon_name: str | None = None, width: int = 140,
           height: int = 38, **kwargs) -> ctk.CTkButton:
    """Przycisk w jednym z wariantów `BUTTON_VARIANTS`, opcjonalnie z ikoną Material Icons po lewej."""
    style = dict(BUTTON_VARIANTS[variant])
    style.update(kwargs)
    image = icon(icon_name, 18, _ICON_COLORS[variant]) if icon_name else None
    return ctk.CTkButton(parent, text=text, command=command, width=width, height=height, image=image, compound="left",
                         font=font(14, bold=True), corner_radius=10, **style)


def variant_for(color: str) -> str:
    """Wariant przycisku odpowiadający dawnemu kolorowi (np. zielone „dalej” → główny niebieski)."""
    return _COLOR_VARIANTS.get(color, "primary")


def action_button(parent, text: str, command, color: str = COLORS["primary"], width: int = 110,
                  icon_name: str | None = None, **kwargs) -> ctk.CTkButton:
    """Mniejszy przycisk akcji (listy, paski narzędzi). `color` wybiera wariant (np. COLORS["danger"])."""
    variant = variant_for(color)
    return button(parent, text, command, variant, icon_name, width=width, height=32, **kwargs)


def card(parent, **kwargs) -> ctk.CTkFrame:
    """Panel z obramowaniem — jak karty w aplikacji mobilnej."""
    options = {"fg_color": COLORS["panel"], "corner_radius": 16, "border_width": 1, "border_color": COLORS["stroke"]}
    options.update(kwargs)
    return ctk.CTkFrame(parent, **options)


def icon_badge(parent, icon_name: str, size: int = 44, color: str = COLORS["primary_text"],
               background: str = COLORS["primary_soft"]) -> ctk.CTkLabel:
    """Ikona na zaokrąglonym tle (nagłówki, kafelki)."""
    return ctk.CTkLabel(parent, text="", image=icon(icon_name, round(size * 0.55), color), width=size, height=size,
                        fg_color=background, corner_radius=12)


def build_header(parent, title: str, subtitle: str | None = None, row: int = 0, icon_name: str | None = None) -> ctk.CTkFrame:
    """Nagłówek ekranu: ikona (domyślnie logo Guardian), tytuł i opis."""
    header = card(parent)
    header.grid(row=row, column=0, sticky="ew", padx=20, pady=(20, 10))
    header.grid_columnconfigure(1, weight=1)
    if icon_name:
        badge = icon_badge(header, icon_name, 52)
    else:
        badge = ctk.CTkLabel(header, text="", image=logo(52))
    badge.grid(row=0, column=0, rowspan=2, padx=(18, 4), pady=16)
    ctk.CTkLabel(header, text=title, font=font(24, bold=True), text_color=COLORS["text"]).grid(
        row=0, column=1, padx=12, pady=(16, 0 if subtitle else 16), sticky="sw" if subtitle else "w"
    )
    if subtitle:
        header.subtitle_label = ctk.CTkLabel(header, text=subtitle, text_color=COLORS["subtle"], justify="left")
        header.subtitle_label.grid(row=1, column=1, padx=12, pady=(0, 16), sticky="nw")
    return header


def build_back_footer(parent, on_back: Callable[[], None], row: int) -> ctk.CTkFrame:
    footer = ctk.CTkFrame(parent, fg_color="transparent")
    footer.grid(row=row, column=0, sticky="ew", padx=20, pady=(8, 18))
    footer.grid_columnconfigure(0, weight=1)
    button(footer, "Wróć do panelu", on_back, "secondary", "arrow_back", width=200).grid(row=0, column=0, sticky="w")
    return footer


def status_colors(error: bool) -> dict:
    """Kolory komunikatu (jak StatusBanner w aplikacji mobilnej) — do `label.configure(**status_colors(...))`."""
    if error:
        return {"text_color": COLORS["danger_text"], "image": icon("error", 18, COLORS["danger_text"])}
    return {"text_color": COLORS["ok_text"], "image": icon("check_circle", 18, COLORS["ok_text"])}


class PasswordEntry(ctk.CTkEntry):
    """Pole hasła: zawsze maskowane (także po wylogowaniu i ponownym wejściu na ekran) + przycisk „oko”.

    Naprawia błąd CTkEntry: `delete()` na pustym polu z podpowiedzią kasował tekst podpowiedzi i zapamiętywał
    puste `show`, przez co przy kolejnym logowaniu hasło było widoczne.
    """

    MASK = "•"

    def __init__(self, parent, **kwargs):
        kwargs["show"] = self.MASK
        self._revealed = False
        # Przycisk mieści się w polu także przy domyślnej (niskiej) wysokości CTkEntry, np. w formularzu „Użytkownicy”.
        height = kwargs.get("height", 28)
        border = kwargs.get("border_width", 2)
        self._eye_size = max(20, min(30, height - 2 * border - 6))
        self._icon_size = min(18, self._eye_size - 4)
        self._eye_space = self._eye_size + border + 8  # miejsce na przycisk po prawej stronie pola
        super().__init__(parent, **kwargs)
        self._eye = ctk.CTkButton(self, text="", width=self._eye_size, height=self._eye_size, corner_radius=6,
                                  fg_color="transparent", hover_color=COLORS["raised"], border_spacing=0,
                                  image=icon("visibility", self._icon_size, COLORS["subtle"]), command=self.toggle_reveal)
        self._eye.place(relx=1.0, x=-(border + 3), rely=0.5, anchor="e")

    @property
    def revealed(self) -> bool:
        return self._revealed

    def toggle_reveal(self) -> None:
        """Pokaż / ukryj hasło."""
        self._revealed = not self._revealed
        self._eye.configure(image=icon("visibility_off" if self._revealed else "visibility", self._icon_size,
                                       COLORS["primary_text"] if self._revealed else COLORS["subtle"]))
        if not self._placeholder_text_active:
            self._entry.configure(show=self._show_char())

    def hide_password(self) -> None:
        if self._revealed:
            self.toggle_reveal()

    def _show_char(self) -> str:
        return "" if self._revealed else self.MASK

    # --- poprawki CTkEntry ----------------------------------------------------------------

    def delete(self, first_index, last_index=None):
        if self._placeholder_text_active:
            return  # pole jest puste — nie kasujemy tekstu podpowiedzi
        super().delete(first_index, last_index)

    def _activate_placeholder(self):
        super()._activate_placeholder()
        self._pre_placeholder_arguments = {"show": self._show_char()}

    def _deactivate_placeholder(self):
        super()._deactivate_placeholder()
        if not self._placeholder_text_active:
            self._entry.configure(show=self._show_char())

    def _create_grid(self):
        super()._create_grid()
        info = self._entry.grid_info()
        padx = info.get("padx", 0)
        left = padx[0] if isinstance(padx, tuple) else int(padx)
        self._entry.grid_configure(padx=(left, self._apply_widget_scaling(self._eye_space)))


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
