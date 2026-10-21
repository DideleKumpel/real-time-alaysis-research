from pathlib import Path
from tkinter import messagebox

import customtkinter as ctk

from app.models.incident import Incident, IncidentStatus, UploadState
from app.services.auth_service import ApiAuthService
from app.services.incident_service import NOTE_MAX_LENGTH, IncidentService
from app.utils.system_utils import reveal_in_folder
from app.views.components import (
    COLORS,
    PageView,
    action_button,
    build_back_footer,
    build_header,
    button,
    card,
    clear_label_image,
    font,
    image_file_to_ctk_image,
)
from app.views.theme import icon
from app.views.video_player import VideoPlayer

THUMB_SIZE = (192, 108)
PLAYER_SIZE = (640, 384)

FILTERS = {
    "Wszystkie": None,
    "Nowe": IncidentStatus.NEW,
    "Potwierdzone": IncidentStatus.CONFIRMED,
    "Fałszywe alarmy": IncidentStatus.FALSE_ALARM,
}

UPLOAD_LABELS = {
    UploadState.LOCAL: ("● tylko na tym komputerze", COLORS["subtle"]),
    UploadState.NEW: ("⟳ czeka na wysłanie", COLORS["warn"]),
    UploadState.METADATA: ("⟳ wysyłanie nagrania", COLORS["warn"]),
    UploadState.VIDEO: ("⟳ wysyłanie miniatury", COLORS["warn"]),
    UploadState.DONE: ("☁ wysłane na serwer", COLORS["ok"]),
}

STATUS_COLORS = {
    IncidentStatus.NEW: COLORS["danger"],
    IncidentStatus.CONFIRMED: COLORS["alert"],
    IncidentStatus.FALSE_ALARM: COLORS["neutral"],
}


def _has_video(incident: Incident) -> bool:
    return bool(incident.video_path) and Path(incident.video_path).exists()


class IncidentRow:
    """Wiersz zdarzenia. Po rozwinięciu („Odtwórz” / „Notatka”) pod spodem pojawia się odtwarzacz i notatka,
    a przyciski akcji zostają widoczne w wierszu. Zmiana statusu odświeża tylko ten wiersz — nagranie gra dalej."""

    def __init__(self, view: "EventsView", parent, index: int, incident: Incident):
        self.view = view
        self.incident = incident
        self.player: VideoPlayer | None = None
        self.panel: ctk.CTkFrame | None = None
        self.note_box: ctk.CTkTextbox | None = None

        self.frame = card(parent, corner_radius=12)
        self.frame.grid(row=index, column=0, sticky="ew", padx=8, pady=6)
        self.frame.grid_columnconfigure(1, weight=1)

        thumbnail = image_file_to_ctk_image(incident.thumbnail_path, THUMB_SIZE)
        thumb = ctk.CTkLabel(self.frame, text="" if thumbnail else "brak miniatury", image=thumbnail, width=THUMB_SIZE[0],
                             height=THUMB_SIZE[1], fg_color=COLORS["panel_alt"], text_color=COLORS["subtle"], corner_radius=10)
        thumb.grid(row=0, column=0, rowspan=2, padx=12, pady=12)
        if _has_video(incident):
            thumb.configure(cursor="hand2")
            thumb.bind("<Button-1>", lambda _e: self.toggle(play=True))

        self.info = ctk.CTkFrame(self.frame, fg_color="transparent")
        self.info.grid(row=0, column=1, sticky="nw", padx=6, pady=(12, 0))
        self.status_chip = ctk.CTkLabel(self.frame, text="", width=130, height=28, corner_radius=14, text_color="white",
                                        font=font(13, bold=True))
        self.status_chip.grid(row=0, column=2, padx=12, pady=(12, 0), sticky="ne")
        self.actions = ctk.CTkFrame(self.frame, fg_color="transparent")
        self.actions.grid(row=1, column=1, columnspan=2, sticky="se", padx=12, pady=12)
        self.render()

    @property
    def expanded(self) -> bool:
        return self.panel is not None

    # --- wygląd ----------------------------------------------------------------------

    def render(self) -> None:
        """Opis, status i przyciski (bez ruszania odtwarzacza)."""
        incident = self.incident
        for child in (*self.info.winfo_children(), *self.actions.winfo_children()):
            child.destroy()

        reason_color = COLORS["danger_text"] if incident.status is IncidentStatus.NEW else COLORS["text"]
        ctk.CTkLabel(self.info, text=incident.reason.label, font=font(16, bold=True), text_color=reason_color).pack(anchor="w")
        ctk.CTkLabel(
            self.info,
            text=f"{incident.started_at:%d.%m.%Y %H:%M:%S} · {incident.camera_name} · {incident.duration_seconds:.0f} s"
                 f" · osób: {incident.persons_count}",
            text_color=COLORS["muted"],
        ).pack(anchor="w")
        if incident.recognized_names:
            ctk.CTkLabel(self.info, text=f"Rozpoznani domownicy: {', '.join(incident.recognized_names)}",
                         text_color=COLORS["subtle"]).pack(anchor="w")
        if not _has_video(incident):
            ctk.CTkLabel(self.info, text="Brak pliku nagrania", text_color=COLORS["warn"]).pack(anchor="w")
        if incident.note and not self.expanded:
            preview = incident.note if len(incident.note) <= 90 else incident.note[:87] + "…"
            ctk.CTkLabel(self.info, text=f"  {preview}", image=icon("edit_note", 16, COLORS["primary_text"]), compound="left",
                         text_color=COLORS["primary_text"], anchor="w").pack(anchor="w")
        upload_text, upload_color = UPLOAD_LABELS[incident.upload_state]
        if incident.last_sync_error and incident.upload_state.is_pending:
            upload_text, upload_color = f"⚠ błąd wysyłki: {incident.last_sync_error}", COLORS["danger_text"]
        ctk.CTkLabel(self.info, text=upload_text, text_color=upload_color, font=font(12)).pack(anchor="w")

        self.status_chip.configure(text=incident.status.label, fg_color=STATUS_COLORS[incident.status])

        has_video = _has_video(incident)
        if self.expanded:
            action_button(self.actions, "Zwiń", self.toggle, COLORS["neutral"], width=90, icon_name="expand_less").pack(side="left", padx=4)
        else:
            action_button(self.actions, "Odtwórz", lambda: self.toggle(play=True), COLORS["primary"], icon_name="play",
                          state="normal" if has_video else "disabled").pack(side="left", padx=4)
        action_button(self.actions, "Pokaż plik", lambda: reveal_in_folder(incident.video_path), COLORS["neutral"],
                      icon_name="folder", width=120, state="normal" if has_video else "disabled").pack(side="left", padx=4)
        action_button(self.actions, "Notatka", self.open_note, COLORS["neutral"], icon_name="edit_note").pack(side="left", padx=4)
        if incident.status is not IncidentStatus.CONFIRMED:
            action_button(self.actions, "Potwierdź", lambda: self.set_status(IncidentStatus.CONFIRMED), "#ea580c",
                          icon_name="warning").pack(side="left", padx=4)
        if incident.status is not IncidentStatus.FALSE_ALARM:
            action_button(self.actions, "Fałszywy alarm", lambda: self.set_status(IncidentStatus.FALSE_ALARM),
                          COLORS["neutral"], width=150, icon_name="check_circle").pack(side="left", padx=4)
        if incident.status is not IncidentStatus.NEW:
            action_button(self.actions, "Przywróć jako nowe", lambda: self.set_status(IncidentStatus.NEW), COLORS["neutral"],
                          width=170, icon_name="history").pack(side="left", padx=4)
        user = self.view.auth_service.current_user
        if user is not None and user.is_admin:  # w API usuwanie incydentu wymaga roli administratora
            action_button(self.actions, "Usuń", self.delete, COLORS["danger"], width=90, icon_name="delete").pack(side="left", padx=4)

    # --- rozwinięcie: odtwarzacz + notatka --------------------------------------------

    def toggle(self, play: bool = False) -> None:
        if self.expanded:
            self.collapse()
        else:
            self.expand(play=play)

    def expand(self, play: bool = False) -> None:
        if self.expanded:
            if play and self.player is not None:
                self.player.play()
            return
        self.view.collapse_others(self)

        self.panel = ctk.CTkFrame(self.frame, fg_color="transparent")
        self.panel.grid(row=2, column=0, columnspan=3, sticky="ew", padx=12, pady=(0, 12))
        self.panel.grid_columnconfigure(1, weight=1)

        if _has_video(self.incident):
            self.player = VideoPlayer(self.panel, self.incident.video_path, PLAYER_SIZE, autoplay=play)
            self.player.grid(row=0, column=0, sticky="nw", padx=(0, 12))
            if self.incident.status is IncidentStatus.NEW:
                self.view.set_message("Po obejrzeniu oznacz zdarzenie jako potwierdzone lub fałszywy alarm.", muted=True)

        notes = card(self.panel, fg_color=COLORS["panel_alt"], corner_radius=12)
        notes.grid(row=0, column=1, sticky="nsew")
        notes.grid_columnconfigure(0, weight=1)
        notes.grid_rowconfigure(2, weight=1)
        ctk.CTkLabel(notes, text="  Notatka", image=icon("edit_note", 18, COLORS["text"]), compound="left",
                     font=font(15, bold=True)).grid(row=0, column=0, padx=14, pady=(12, 0), sticky="w")
        ctk.CTkLabel(notes, text="Np. „kurier”, „sąsiad”. Widoczna dla domowników także w aplikacji mobilnej.",
                     text_color=COLORS["subtle"], font=font(12), wraplength=360, justify="left").grid(
            row=1, column=0, padx=14, sticky="w")
        self.note_box = ctk.CTkTextbox(notes, height=150, wrap="word")
        self.note_box.grid(row=2, column=0, padx=14, pady=8, sticky="nsew")
        if self.incident.note:
            self.note_box.insert("1.0", self.incident.note)
        button(notes, "Zapisz notatkę", self.save_note, "primary", "save", width=170, height=34).grid(
            row=3, column=0, padx=14, pady=(0, 14), sticky="w")

        self.render()
        self.view.scroll_into_view(self)

    def collapse(self) -> None:
        if self.panel is None:
            return
        self.panel.destroy()  # zamyka też odtwarzacz (zwalnia plik)
        self.panel = self.player = self.note_box = None
        self.render()

    def open_note(self) -> None:
        self.expand(play=False)
        if self.note_box is not None:
            self.note_box.focus_set()
            self.note_box.see("end")

    def _note_text(self) -> str | None:
        """Treść z pola notatki (gdy wiersz jest rozwinięty); None = pole niewidoczne, notatka bez zmian."""
        if self.note_box is None:
            return None
        text = self.note_box.get("1.0", "end").strip()
        if len(text) > NOTE_MAX_LENGTH:
            self.view.set_message(f"Notatka przycięta do {NOTE_MAX_LENGTH} znaków.", error=True)
        return text

    # --- akcje -----------------------------------------------------------------------

    def set_status(self, status: IncidentStatus) -> None:
        updated = self.view.incident_service.set_status(self.incident.id, status, self._note_text())
        if updated is None:
            return
        self.incident = updated
        self.render()
        self.view.after_change(f"Incydent #{self.incident.id}: {status.label}")

    def save_note(self) -> None:
        updated = self.view.incident_service.save_note(self.incident.id, self._note_text() or "")
        if updated is None:
            return
        self.incident = updated
        self.render()
        self.view.after_change("Notatka zapisana." if updated.note else "Notatka usunięta.")

    def delete(self) -> None:
        if not messagebox.askyesno("Usuń incydent", "Usunąć incydent razem z nagraniem (także z serwera)?", parent=self.view):
            return
        self.collapse()  # zwolnienie pliku nagrania przed usunięciem
        self.view.incident_service.delete_incident(self.incident.id)
        self.frame.destroy()
        self.view.rows.remove(self)
        self.view.after_change(f"Usunięto incydent #{self.incident.id}")


class EventsView(PageView):
    def __init__(self, parent, on_back, incident_service: IncidentService, auth_service: ApiAuthService):
        super().__init__(parent)
        self.incident_service = incident_service
        self.auth_service = auth_service
        self.rows: list[IncidentRow] = []

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        header = build_header(self, "Zdarzenia", "Incydenty zapisane przez system: obca osoba lub osoba bez widocznej twarzy.",
                              icon_name="notifications")
        self.subtitle = header.subtitle_label

        toolbar = card(self, corner_radius=12)
        toolbar.grid(row=1, column=0, sticky="ew", padx=20, pady=4)
        toolbar.grid_columnconfigure(1, weight=1)
        self.filter = ctk.CTkSegmentedButton(toolbar, values=list(FILTERS), command=lambda _: self.refresh())
        self.filter.set("Wszystkie")
        self.filter.grid(row=0, column=0, padx=14, pady=12, sticky="w")
        self.status_label = ctk.CTkLabel(toolbar, text="", text_color=COLORS["ok_text"], compound="left")
        self.status_label.grid(row=0, column=1, padx=14, sticky="w")
        action_button(toolbar, "Odśwież", self.refresh, COLORS["neutral"], icon_name="refresh").grid(row=0, column=2, padx=14, pady=12)

        self.list_container = ctk.CTkScrollableFrame(self, fg_color=COLORS["panel_alt"])
        self.list_container.grid(row=2, column=0, padx=20, pady=8, sticky="nsew")
        self.list_container.grid_columnconfigure(0, weight=1)

        build_back_footer(self, on_back, row=3)

    def show_filter(self, label: str) -> None:
        self.filter.set(label)

    def on_hide(self) -> None:
        super().on_hide()
        self.collapse_others(None)  # nie odtwarzamy w tle

    def refresh(self):
        # Odświeżenie przy rozwiniętym wierszu (np. nowy alarm) przebudowałoby listę i przerwało nagranie.
        if any(row.expanded for row in self.rows):
            self._update_subtitle()
            return
        for child in self.list_container.winfo_children():
            child.destroy()
        self.rows = []

        incidents = self.incident_service.list_incidents(FILTERS[self.filter.get()])
        self._update_subtitle(len(incidents))
        if not incidents:
            ctk.CTkLabel(self.list_container, text="Brak zdarzeń w tej kategorii.", text_color=COLORS["muted"]).grid(
                row=0, column=0, padx=16, pady=20, sticky="w"
            )
            return
        for index, incident in enumerate(incidents):
            self.rows.append(IncidentRow(self, self.list_container, index, incident))

    def _update_subtitle(self, shown: int | None = None) -> None:
        shown = len(self.rows) if shown is None else shown
        new_count = self.incident_service.count(IncidentStatus.NEW)
        pending = self.incident_service.pending_upload_count()
        self.subtitle.configure(text=f"Wyświetlono: {shown} · nowe incydenty: {new_count}"
                                     + (f" · czeka na wysłanie: {pending}" if pending else ""))

    # --- dla wierszy -------------------------------------------------------------------

    def collapse_others(self, keep: IncidentRow | None) -> None:
        for row in self.rows:
            if row is not keep:
                row.collapse()

    def scroll_into_view(self, row: IncidentRow) -> None:
        """Przewija listę tak, by rozwinięty wiersz był widoczny."""
        def scroll():
            canvas = self.list_container._parent_canvas
            total = self.list_container.winfo_height()
            if total > 0:
                canvas.yview_moveto(max(0.0, row.frame.winfo_y() / total))
        self.after(50, scroll)

    def after_change(self, message: str) -> None:
        self.set_message(message)
        self._update_subtitle()

    def set_message(self, text: str, error: bool = False, muted: bool = False) -> None:
        if not text:
            clear_label_image(self.status_label)
            return
        color = COLORS["danger_text"] if error else COLORS["muted"] if muted else COLORS["ok_text"]
        name = "error" if error else "info" if muted else "check_circle"
        self.status_label.configure(text=f"  {text}", text_color=color, image=icon(name, 16, color))
