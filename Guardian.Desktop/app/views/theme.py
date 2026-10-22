"""Wygląd aplikacji wspólny z aplikacją mobilną (Guardian.APP/Resources/Styles): paleta, font Open Sans,
ikony Material Icons i logo Guardian.

Zasoby leżą w `assets/` (kopie z aplikacji mobilnej):
- `fonts/OpenSans-*.ttf` — font interfejsu (SIL Open Font License),
- `fonts/MaterialIconsRound-Regular.otf` — ikony Google Material Icons (Apache 2.0); tkinter nie rysuje fontów
  z pliku, więc ikony są renderowane do obrazków przez Pillow,
- `logo.png`, `guardian.ico` — tarcza z obiektywem (źródło: `logo.svg`).
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import customtkinter as ctk
from PIL import Image, ImageDraw, ImageFont

from core.logger import get_logger

logger = get_logger(__name__)

ASSETS = Path(__file__).resolve().parents[2] / "assets"
FONTS = ASSETS / "fonts"
ICON_FONT = FONTS / "MaterialIconsRound-Regular.otf"
LOGO = ASSETS / "logo.png"
WINDOW_ICON = ASSETS / "guardian.ico"

FONT_FAMILY = "Open Sans"
FALLBACK_FAMILY = "Segoe UI"

# Te same wartości co Guardian.APP/Resources/Styles/Colors.xaml. Stare klucze zostają (używają ich widoki).
COLORS = {
    "bg": "#0f172a",
    "panel": "#111827",
    "panel_alt": "#0b1220",
    "raised": "#1e293b",
    "stroke": "#1f2a3d",
    "stroke_strong": "#334155",
    "text": "#f8fafc",
    "muted": "#cbd5e1",
    "subtle": "#94a3b8",
    "faint": "#64748b",
    "primary": "#2563eb",
    "primary_hover": "#1d4ed8",
    "primary_soft": "#172554",
    "primary_text": "#93c5fd",
    "neutral": "#475569",
    "neutral_hover": "#334155",
    "ok": "#22c55e",
    "ok_text": "#a7f3d0",
    "ok_soft": "#052e1a",
    "warn": "#fbbf24",
    "warn_text": "#fde68a",
    "warn_soft": "#3a2a05",
    "danger": "#ef4444",
    "danger_hover": "#dc2626",
    "danger_text": "#fca5a5",
    "danger_soft": "#3b0a0a",
    "alert": "#f97316",
    "alert_hover": "#ea580c",
}

# Kody znaków w foncie Material Icons Round (te same co Guardian.APP/Theme.cs → Icons).
ICONS = {
    "notifications": "\ue7f4",
    "notifications_active": "\ue7f7",
    "face": "\ue87c",
    "person": "\ue7fd",
    "person_add": "\ue7fe",
    "group": "\ue7ef",
    "family": "\uf1a2",
    "shield": "\ue9e0",
    "verified_user": "\ue8e8",
    "videocam": "\ue04b",
    "live": "\ue639",
    "play": "\ue037",
    "camera": "\ue412",
    "gallery": "\ue413",
    "folder": "\ue2c7",
    "delete": "\ue872",
    "delete_forever": "\ue92b",
    "logout": "\ue9ba",
    "login": "\uea77",
    "lock": "\ue897",
    "mail": "\ue158",
    "key": "\ue73c",
    "check_circle": "\ue86c",
    "cancel": "\ue5c9",
    "schedule": "\ue8b5",
    "error": "\ue000",
    "warning": "\ue002",
    "info": "\ue88e",
    "server": "\ue875",
    "refresh": "\ue5d5",
    "save": "\ue161",
    "settings": "\ue8b8",
    "tune": "\ue429",
    "add": "\ue145",
    "arrow_back": "\ue5c4",
    "arrow_forward": "\ue5c8",
    "dashboard": "\ue871",
    "cloud_done": "\ue2bf",
    "cloud_off": "\ue2c1",
    "sync": "\ue627",
    "link": "\ue157",
    "history": "\ue889",
    "badge": "\uea67",
    "pause": "\ue034",
    "edit_note": "\ue745",
    "expand_less": "\ue5ce",
    "visibility": "\ue8f4",
    "visibility_off": "\ue8f5",
    "close": "\ue5cd",
    "computer": "\ue30a",
}


def _register_fonts() -> bool:
    """Fonty z `assets/fonts` tylko dla tego procesu (Windows) — bez instalowania w systemie."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes

        fr_private = 0x10
        added = 0
        for path in FONTS.glob("OpenSans-*.ttf"):
            added += ctypes.windll.gdi32.AddFontResourceExW(str(path), fr_private, 0)
        return added > 0
    except Exception:
        logger.exception("Nie udało się załadować fontu Open Sans")
        return False


def _set(theme: dict, widget: str, **values) -> None:
    """Aplikacja ma jeden, ciemny motyw — ta sama wartość dla trybu jasnego i ciemnego."""
    for key, value in values.items():
        theme[widget][key] = [value, value] if isinstance(value, str) and value != "transparent" else value


def apply_theme() -> None:
    """Motyw customtkinter w kolorach Guardian. Wywołać przed utworzeniem okna."""
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")
    family = FONT_FAMILY if _register_fonts() else FALLBACK_FAMILY
    theme = ctk.ThemeManager.theme
    c = COLORS

    _set(theme, "CTk", fg_color=c["bg"])
    _set(theme, "CTkToplevel", fg_color=c["bg"])
    _set(theme, "CTkFrame", corner_radius=14, fg_color=c["panel"], top_fg_color=c["panel_alt"], border_color=c["stroke"])
    _set(theme, "CTkButton", corner_radius=10, fg_color=c["primary"], hover_color=c["primary_hover"],
         border_color=c["stroke_strong"], text_color=c["text"], text_color_disabled=c["faint"])
    _set(theme, "CTkLabel", text_color=c["text"])
    _set(theme, "CTkEntry", corner_radius=10, border_width=1, fg_color=c["panel_alt"], border_color=c["stroke_strong"],
         text_color=c["text"], placeholder_text_color=c["faint"])
    _set(theme, "CTkTextbox", corner_radius=10, border_width=1, fg_color=c["panel_alt"], border_color=c["stroke_strong"],
         text_color=c["text"], scrollbar_button_color=c["stroke_strong"], scrollbar_button_hover_color=c["neutral"])
    _set(theme, "CTkOptionMenu", corner_radius=10, fg_color=c["raised"], button_color=c["stroke_strong"],
         button_hover_color=c["neutral"], text_color=c["text"], text_color_disabled=c["faint"])
    _set(theme, "CTkComboBox", corner_radius=10, border_width=1, fg_color=c["panel_alt"], border_color=c["stroke_strong"],
         button_color=c["stroke_strong"], button_hover_color=c["neutral"], text_color=c["text"])
    _set(theme, "DropdownMenu", fg_color=c["raised"], hover_color=c["stroke_strong"], text_color=c["text"])
    _set(theme, "CTkSegmentedButton", corner_radius=10, border_width=2, fg_color=c["raised"],
         selected_color=c["primary"], selected_hover_color=c["primary_hover"], unselected_color=c["raised"],
         unselected_hover_color=c["stroke_strong"], text_color=c["text"], text_color_disabled=c["faint"])
    _set(theme, "CTkSwitch", fg_color=c["stroke_strong"], progress_color=c["primary"], button_color=c["text"],
         button_hover_color="#ffffff", text_color=c["text"])
    _set(theme, "CTkCheckBox", corner_radius=6, border_width=2, fg_color=c["primary"], border_color=c["subtle"],
         hover_color=c["primary_hover"], checkmark_color=c["text"], text_color=c["text"])
    _set(theme, "CTkRadioButton", fg_color=c["primary"], border_color=c["subtle"], hover_color=c["primary_hover"],
         text_color=c["text"])
    _set(theme, "CTkSlider", fg_color=c["stroke_strong"], progress_color=c["primary_text"], button_color=c["primary"],
         button_hover_color=c["primary_hover"])
    _set(theme, "CTkProgressBar", fg_color=c["stroke_strong"], progress_color=c["primary"])
    _set(theme, "CTkScrollbar", button_color=c["stroke_strong"], button_hover_color=c["neutral"])
    _set(theme, "CTkScrollableFrame", label_fg_color=c["raised"])
    theme["CTkFont"]["family"] = family
    theme["CTkFont"]["size"] = 14
    logger.info("Motyw interfejsu: font %s", family)


@lru_cache(maxsize=256)
def icon(name: str, size: int = 18, color: str = COLORS["text"]) -> ctk.CTkImage | None:
    """Ikona Material Icons jako obrazek (renderowana w 3× rozdzielczości — ostra także przy skalowaniu ekranu)."""
    glyph = ICONS.get(name)
    if glyph is None or not ICON_FONT.exists():
        return None
    scale = 3
    px = size * scale
    font = ImageFont.truetype(str(ICON_FONT), px)
    image = Image.new("RGBA", (px, px), (0, 0, 0, 0))
    ImageDraw.Draw(image).text((px / 2, px / 2), glyph, font=font, fill=color, anchor="mm")
    return ctk.CTkImage(light_image=image, dark_image=image, size=(size, size))


@lru_cache(maxsize=8)
def logo(height: int) -> ctk.CTkImage | None:
    """Logo Guardian (tarcza z obiektywem) o zadanej wysokości."""
    if not LOGO.exists():
        return None
    with Image.open(LOGO) as source:
        image = source.convert("RGBA")
    width = round(image.width * height / image.height)
    return ctk.CTkImage(light_image=image, dark_image=image, size=(width, height))


def set_window_icon(window) -> None:
    if WINDOW_ICON.exists() and sys.platform == "win32":
        try:
            window.iconbitmap(str(WINDOW_ICON))
        except Exception:
            logger.exception("Nie udało się ustawić ikony okna")
