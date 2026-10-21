from pathlib import Path
from tkinter import messagebox

import customtkinter as ctk

from app.models.incident import Incident, IncidentStatus, UploadState
from app.services.auth_service import ApiAuthService
from app.services.incident_service import IncidentService
from app.utils.system_utils import open_path, reveal_in_folder
from app.views.components import COLORS, PageView, action_button, build_back_footer, build_header, image_file_to_ctk_image, button, card

THUMB_SIZE = (192, 108)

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


class EventsView(PageView):
    def __init__(self, parent, on_back, incident_service: IncidentService, auth_service: ApiAuthService):
        super().__init__(parent)
        self.incident_service = incident_service
        self.auth_service = auth_service

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        header = build_header(self, "Zdarzenia", "Incydenty zapisane przez system: obca osoba lub osoba bez widocznej twarzy.", icon_name="notifications")
        self.subtitle = header.subtitle_label

        toolbar = card(self, corner_radius=12)
        toolbar.grid(row=1, column=0, sticky="ew", padx=20, pady=4)
        toolbar.grid_columnconfigure(1, weight=1)
        self.filter = ctk.CTkSegmentedButton(toolbar, values=list(FILTERS), command=lambda _: self.refresh())
        self.filter.set("Wszystkie")
        self.filter.grid(row=0, column=0, padx=14, pady=12, sticky="w")
        self.status_label = ctk.CTkLabel(toolbar, text="", text_color=COLORS["ok_text"])
        self.status_label.grid(row=0, column=1, padx=14, sticky="w")
        action_button(toolbar, "Odśwież", self.refresh, COLORS["neutral"]).grid(row=0, column=2, padx=14, pady=12)

        self.list_container = ctk.CTkScrollableFrame(self, fg_color=COLORS["panel_alt"])
        self.list_container.grid(row=2, column=0, padx=20, pady=8, sticky="nsew")
        self.list_container.grid_columnconfigure(0, weight=1)

        build_back_footer(self, on_back, row=3)

    def show_filter(self, label: str) -> None:
        self.filter.set(label)

    def refresh(self):
        for child in self.list_container.winfo_children():
            child.destroy()

        incidents = self.incident_service.list_incidents(FILTERS[self.filter.get()])
        new_count = self.incident_service.count(IncidentStatus.NEW)
        pending = self.incident_service.pending_upload_count()
        self.subtitle.configure(text=f"Wyświetlono: {len(incidents)} · nowe incydenty: {new_count}"
                                     + (f" · czeka na wysłanie: {pending}" if pending else ""))

        if not incidents:
            ctk.CTkLabel(self.list_container, text="Brak zdarzeń w tej kategorii.", text_color=COLORS["muted"]).grid(
                row=0, column=0, padx=16, pady=20, sticky="w"
            )
            return

        for index, incident in enumerate(incidents):
            self._build_row(index, incident)

    def _build_row(self, index: int, incident: Incident) -> None:
        row = card(self.list_container, corner_radius=12)
        row.grid(row=index, column=0, sticky="ew", padx=8, pady=6)
        row.grid_columnconfigure(1, weight=1)

        thumbnail = image_file_to_ctk_image(incident.thumbnail_path, THUMB_SIZE)
        ctk.CTkLabel(row, text="" if thumbnail else "brak miniatury", image=thumbnail, width=THUMB_SIZE[0], height=THUMB_SIZE[1],
                     fg_color=COLORS["panel_alt"], text_color=COLORS["subtle"]).grid(row=0, column=0, rowspan=2, padx=12, pady=12)

        info = ctk.CTkFrame(row, fg_color="transparent")
        info.grid(row=0, column=1, sticky="nw", padx=6, pady=(12, 0))
        reason_color = COLORS["danger"] if incident.status is IncidentStatus.NEW else COLORS["text"]
        ctk.CTkLabel(info, text=incident.reason.label, font=ctk.CTkFont(size=16, weight="bold"), text_color=reason_color).pack(anchor="w")
        ctk.CTkLabel(
            info,
            text=f"{incident.started_at:%d.%m.%Y %H:%M:%S} · {incident.camera_name} · {incident.duration_seconds:.0f} s · osób: {incident.persons_count}",
            text_color=COLORS["muted"],
        ).pack(anchor="w")
        if incident.recognized_names:
            ctk.CTkLabel(info, text=f"Rozpoznani domownicy: {', '.join(incident.recognized_names)}", text_color=COLORS["subtle"]).pack(anchor="w")
        if not incident.video_path or not Path(incident.video_path).exists():
            ctk.CTkLabel(info, text="Brak pliku nagrania", text_color=COLORS["warn"]).pack(anchor="w")
        upload_text, upload_color = UPLOAD_LABELS[incident.upload_state]
        if incident.last_sync_error and incident.upload_state.is_pending:
            upload_text, upload_color = f"⚠ błąd wysyłki: {incident.last_sync_error}", COLORS["danger_text"]
        ctk.CTkLabel(info, text=upload_text, text_color=upload_color, font=ctk.CTkFont(size=12)).pack(anchor="w")

        ctk.CTkButton(row, text=incident.status.label, width=130, height=28, state="disabled",
                      fg_color=STATUS_COLORS[incident.status], text_color_disabled="white").grid(row=0, column=2, padx=12, pady=(12, 0), sticky="ne")

        actions = ctk.CTkFrame(row, fg_color="transparent")
        actions.grid(row=1, column=1, columnspan=2, sticky="se", padx=12, pady=12)
        has_video = bool(incident.video_path) and Path(incident.video_path).exists()
        action_button(actions, "Odtwórz", lambda: self._play(incident), COLORS["primary"],
                      state="normal" if has_video else "disabled").pack(side="left", padx=4)
        action_button(actions, "Pokaż plik", lambda: reveal_in_folder(incident.video_path), COLORS["neutral"],
                      state="normal" if has_video else "disabled").pack(side="left", padx=4)
        if incident.status is not IncidentStatus.CONFIRMED:
            action_button(actions, "Potwierdź", lambda: self._set_status(incident, IncidentStatus.CONFIRMED), "#ea580c", icon_name="warning").pack(side="left", padx=4)
        if incident.status is not IncidentStatus.FALSE_ALARM:
            action_button(actions, "Fałszywy alarm", lambda: self._set_status(incident, IncidentStatus.FALSE_ALARM),
                          COLORS["neutral"], width=130).pack(side="left", padx=4)
        user = self.auth_service.current_user
        if user is not None and user.is_admin:  # w API usuwanie incydentu wymaga roli administratora
            action_button(actions, "Usuń", lambda: self._delete(incident), COLORS["danger"], width=80).pack(side="left", padx=4)

    def _play(self, incident: Incident) -> None:
        try:
            open_path(incident.video_path)
        except OSError as exc:
            self.status_label.configure(text=f"Nie można otworzyć nagrania: {exc}", text_color=COLORS["danger_text"])
            return
        if incident.status is IncidentStatus.NEW:
            self.status_label.configure(text="Po obejrzeniu oznacz zdarzenie jako potwierdzone lub fałszywy alarm.",
                                        text_color=COLORS["muted"])

    def _set_status(self, incident: Incident, status: IncidentStatus) -> None:
        self.incident_service.set_status(incident.id, status)
        self.status_label.configure(text=f"Incydent #{incident.id}: {status.label}", text_color=COLORS["ok_text"])
        self.refresh()

    def _delete(self, incident: Incident) -> None:
        if not messagebox.askyesno("Usuń incydent", "Usunąć incydent razem z nagraniem (także z serwera)?", parent=self):
            return
        self.incident_service.delete_incident(incident.id)
        self.status_label.configure(text=f"Usunięto incydent #{incident.id}", text_color=COLORS["ok_text"])
        self.refresh()
