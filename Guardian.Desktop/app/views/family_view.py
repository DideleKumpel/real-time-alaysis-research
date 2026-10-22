from tkinter import messagebox

import customtkinter as ctk

from app.api.dto import DeviceSummary
from app.models.user import UserRole
from app.services.auth_service import ApiAuthService, AuthError
from app.services.family_service import MAX_NAME_LENGTH, FamilyOverview, FamilyService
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
    icon_badge,
    run_in_background,
)
from app.views.theme import icon

FIELD_WIDTH = 360
DEVICE_COLUMNS = ["Stacja", "Stan", "Ostatnio widziana", "Wersja", ""]


def _date(value) -> str:
    return f"{value:%d.%m.%Y %H:%M}" if value else "—"


class FamilyView(PageView):
    """Ustawienia rodziny dla administratora: nazwa rodziny, nazwa tej stacji, pozostałe stacje, usunięcie rodziny."""

    tick_interval_ms = 2000  # stan synchronizacji tej stacji

    def __init__(self, parent, on_back, family_service: FamilyService, auth_service: ApiAuthService, server_url,
                 sync_status, on_family_deleted):
        super().__init__(parent)
        self.family = family_service
        self.auth = auth_service
        self.server_url = server_url        # () -> str
        self.sync_status = sync_status      # () -> str
        self.on_family_deleted = on_family_deleted
        self._busy = False
        self._loading = False

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        header = build_header(self, "Rodzina i stacja", " ", icon_name="family")
        self.subtitle = header.subtitle_label

        body = ctk.CTkScrollableFrame(self, fg_color="transparent")
        body.grid(row=1, column=0, sticky="nsew", padx=16, pady=4)
        body.grid_columnconfigure((0, 1), weight=1, uniform="family")

        # --- rodzina ---
        family = self._card(body, 0, 0, "family", "Nazwa rodziny", "Widoczna dla domowników w aplikacji mobilnej i na ekranie logowania.")
        self.family_name = self._entry(family, "Nazwa rodziny")
        self.family_button = self._submit(family, "Zapisz nazwę rodziny", self._save_family_name)
        self.family_info = ctk.CTkLabel(family, text="", text_color=COLORS["muted"], justify="left", anchor="w")
        self.family_info.pack(anchor="w", padx=18, pady=(6, 0))
        self.family_status = self._status(family)

        # --- ta stacja ---
        station = self._card(body, 0, 1, "computer", "Ta stacja",
                             "Nazwa komputera, na którym działa monitoring — pojawia się przy incydentach w aplikacji mobilnej.")
        self.station_name = self._entry(station, "Nazwa stacji")
        self.station_button = self._submit(station, "Zapisz nazwę stacji", self._save_station_name)
        self.station_info = ctk.CTkLabel(station, text="", text_color=COLORS["muted"], justify="left", anchor="w",
                                         wraplength=FIELD_WIDTH + 80)
        self.station_info.pack(anchor="w", padx=18, pady=(6, 0))
        self.station_status = self._status(station)

        # --- wszystkie stacje rodziny ---
        devices = self._card(body, 1, 0, "videocam", "Stacje rodziny",
                             "Odłączona stacja traci dostęp do serwera (jej klucz przestaje działać), historia zdarzeń zostaje. "
                             "Ponowne podłączenie wymaga sparowania w kreatorze na tamtym komputerze.", columnspan=2)
        top = ctk.CTkFrame(devices, fg_color="transparent")
        top.pack(fill="x", padx=18, pady=(0, 4))
        self.devices_status = ctk.CTkLabel(top, text="", compound="left", anchor="w", justify="left", wraplength=900)
        self.devices_status.pack(side="left")
        button(top, "Odśwież", self._load, "secondary", "refresh", width=120, height=32).pack(side="right")
        self.table = ctk.CTkFrame(devices, fg_color="transparent")
        self.table.pack(fill="x", padx=12, pady=(0, 14))
        for column in range(len(DEVICE_COLUMNS)):
            self.table.grid_columnconfigure(column, weight=1 if column < len(DEVICE_COLUMNS) - 1 else 0)

        # --- usunięcie rodziny (właściciel) ---
        self.danger = self._card(body, 2, 0, "delete_forever", "Usunięcie rodziny",
                                 "Nieodwracalne: usuwa rodzinę na serwerze razem z członkostwami, stacjami, incydentami, nagraniami "
                                 "i profilami twarzy. Konta domowników zostają. Dane lokalne tej stacji zostają na dysku.",
                                 columnspan=2, danger=True)
        self.delete_button = button(self.danger, "Usuń rodzinę…", self._delete_family, "danger", "delete_forever", width=220)
        self.delete_button.pack(anchor="w", padx=18, pady=(4, 4))
        self.delete_status = self._status(self.danger)

        build_back_footer(self, on_back, row=2)

    # --- budowa ------------------------------------------------------------------------

    @staticmethod
    def _card(parent, row: int, column: int, icon_name: str, title: str, subtitle: str, columnspan: int = 1,
              danger: bool = False) -> ctk.CTkFrame:
        frame = card(parent, border_color=COLORS["danger"]) if danger else card(parent)
        frame.grid(row=row, column=column, columnspan=columnspan, sticky="nsew", padx=6, pady=6)
        top = ctk.CTkFrame(frame, fg_color="transparent")
        top.pack(fill="x", padx=18, pady=(16, 6))
        if danger:
            icon_badge(top, icon_name, 40, COLORS["danger_text"], COLORS["danger_soft"]).pack(side="left")
        else:
            icon_badge(top, icon_name, 40).pack(side="left")
        ctk.CTkLabel(top, text=title, font=font(17, bold=True)).pack(side="left", padx=12)
        ctk.CTkLabel(frame, text=subtitle, text_color=COLORS["subtle"], wraplength=FIELD_WIDTH * (2 if columnspan > 1 else 1) + 80,
                     justify="left", font=font(12)).pack(anchor="w", padx=18, pady=(0, 10))
        return frame

    @staticmethod
    def _entry(parent, placeholder: str) -> ctk.CTkEntry:
        entry = ctk.CTkEntry(parent, width=FIELD_WIDTH, height=40, placeholder_text=placeholder)
        entry.pack(anchor="w", padx=18, pady=4)
        return entry

    @staticmethod
    def _submit(parent, text: str, command) -> ctk.CTkButton:
        widget = button(parent, text, command, "primary", "save", width=FIELD_WIDTH)
        widget.pack(anchor="w", padx=18, pady=(10, 4))
        return widget

    @staticmethod
    def _status(parent) -> ctk.CTkLabel:
        label = ctk.CTkLabel(parent, text="", wraplength=FIELD_WIDTH + 80, justify="left", compound="left", anchor="w")
        label.pack(anchor="w", padx=18, pady=(2, 16))
        return label

    @staticmethod
    def _show(label: ctk.CTkLabel, text: str, kind: str):
        color, name = {"ok": (COLORS["ok_text"], "check_circle"), "error": (COLORS["danger_text"], "error"),
                       "muted": (COLORS["subtle"], "schedule")}[kind]
        label.configure(text=f"  {text}", text_color=color, image=icon(name, 16, color))

    def _is_owner(self) -> bool:
        user = self.auth.current_user
        return user is not None and user.role is UserRole.OWNER

    # --- odświeżanie -------------------------------------------------------------------

    def refresh(self):
        user = self.auth.current_user
        if user is None:
            return
        credentials = self.family.connection.credentials
        if credentials is not None:
            self._set_entry(self.family_name, credentials.family_name)
            self._set_entry(self.station_name, credentials.device_name)
        self._render_station_info()
        for label in (self.family_status, self.station_status, self.delete_status, self.devices_status):
            clear_label_image(label)
        if self._is_owner():
            self.danger.grid()
        else:
            self.danger.grid_remove()
        if not user.is_admin:
            self.subtitle.configure(text="Ustawienia rodziny może zmieniać tylko administrator.")
            return
        self._load()

    def tick(self):
        self._render_station_info()

    @staticmethod
    def _set_entry(entry: ctk.CTkEntry, value: str):
        entry.delete(0, "end")
        entry.insert(0, value)

    def _render_station_info(self):
        credentials = self.family.connection.credentials
        if credentials is None:
            self.station_info.configure(text="")
            return
        self.station_info.configure(text=f"Serwer: {self.server_url()}\nSynchronizacja: {self.sync_status()}\n"
                                         f"ID stacji: {credentials.device_id}")

    def _load(self):
        if self._loading:
            return
        self._loading = True
        self._show(self.devices_status, "Wczytywanie z serwera…", "muted")

        def done(overview: FamilyOverview | None, error):
            self._loading = False
            if not self.visible:
                return
            if error is not None:
                self._render_devices([])
                message = str(error) if isinstance(error, AuthError) else f"Nieoczekiwany błąd: {error}"
                self._show(self.devices_status, f"{message} — ustawienia rodziny wymagają połączenia z serwerem.", "error")
                return
            self._render_overview(overview)
            clear_label_image(self.devices_status)

        run_in_background(self, self.family.load, done)

    def _render_overview(self, overview: FamilyOverview):
        details = overview.family
        user = self.auth.current_user
        role = user.role.label if user else details.role.label
        self.subtitle.configure(text=f"Rodzina „{details.name}” · Twoja rola: {role}")
        self.family_info.configure(text=f"Członkowie: {details.members_count} · aktywne stacje: {details.devices_count}\n"
                                        f"Utworzona: {_date(details.created_at)}")
        if not self._busy:  # nie nadpisujemy tego, co administrator właśnie wpisuje
            credentials = self.family.connection.credentials
            if credentials is not None and self.focus_get() not in (self.family_name._entry, self.station_name._entry):
                self._set_entry(self.family_name, credentials.family_name)
                self._set_entry(self.station_name, credentials.device_name)
        self._render_devices(overview.devices)

    def _render_devices(self, devices: list[DeviceSummary]):
        for child in self.table.winfo_children():
            child.destroy()
        for column, label in enumerate(DEVICE_COLUMNS):
            ctk.CTkLabel(self.table, text=label, font=font(14, bold=True), text_color=COLORS["subtle"]).grid(
                row=0, column=column, padx=8, pady=(6, 6), sticky="w")
        this = self.family.this_device_id
        for row, device in enumerate(devices, start=1):
            if device.is_revoked:
                state, color = f"odłączona {_date(device.revoked_at)}", COLORS["subtle"]
            elif device.is_online:
                state, color = "online", COLORS["ok_text"]
            else:
                state, color = "offline", COLORS["warn_text"]
            name = device.name + (" (ta stacja)" if device.id == this else "")
            values = [(name, COLORS["text"]), (state, color), (_date(device.last_seen_at), COLORS["muted"]),
                      (device.app_version or "—", COLORS["muted"])]
            for column, (value, text_color) in enumerate(values):
                ctk.CTkLabel(self.table, text=value, text_color=text_color).grid(row=row, column=column, padx=8, pady=6, sticky="w")
            if device.id != this and not device.is_revoked:
                actions = ctk.CTkFrame(self.table, fg_color="transparent")
                actions.grid(row=row, column=len(DEVICE_COLUMNS) - 1, padx=4, pady=4, sticky="e")
                action_button(actions, "Zmień nazwę", lambda d=device: self._rename_other(d), COLORS["primary"],
                              width=130).pack(side="left", padx=3)
                action_button(actions, "Odłącz", lambda d=device: self._revoke(d), COLORS["danger"], width=100).pack(side="left", padx=3)

    # --- akcje ---------------------------------------------------------------------------

    def _run(self, task, status: ctk.CTkLabel, done_text, on_success=None):
        if self._busy:
            return
        self._busy = True
        buttons = (self.family_button, self.station_button, self.delete_button)
        for widget in buttons:
            widget.configure(state="disabled")
        self._show(status, "Zapisywanie…", "muted")

        def done(result, error):
            self._busy = False
            for widget in buttons:
                widget.configure(state="normal")
            if error is not None:
                message = str(error) if isinstance(error, AuthError) else f"Nieoczekiwany błąd: {error}"
                self._show(status, message, "error")
                return
            if on_success is not None and on_success(result) is False:
                return
            self._show(status, done_text(result) if callable(done_text) else done_text, "ok")
            self._load()

        run_in_background(self, task, done)

    def _save_family_name(self):
        name = self.family_name.get()
        self._run(lambda: self.family.rename_family(name), self.family_status,
                  lambda new: f"Zapisano nazwę rodziny: „{new}”.", lambda new: self._set_entry(self.family_name, new))

    def _save_station_name(self):
        name = self.station_name.get()
        device_id = self.family.this_device_id
        if device_id is None:
            return
        self._run(lambda: self.family.rename_device(device_id, name), self.station_status,
                  lambda new: f"Zapisano nazwę stacji: „{new}”.", lambda new: self._set_entry(self.station_name, new))

    def _rename_other(self, device: DeviceSummary):
        dialog = ctk.CTkInputDialog(title="Zmień nazwę stacji",
                                    text=f"Nowa nazwa stacji „{device.name}” (maks. {MAX_NAME_LENGTH} znaków):")
        name = dialog.get_input()
        if name is None or not name.strip() or name.strip() == device.name:
            return
        self._run(lambda: self.family.rename_device(device.id, name), self.devices_status,
                  lambda new: f"Zmieniono nazwę stacji na „{new}”.")

    def _revoke(self, device: DeviceSummary):
        if not messagebox.askyesno("Odłącz stację",
                                   f"Odłączyć stację „{device.name}”?\n\nJej klucz przestanie działać od razu — nie będzie "
                                   "wysyłać incydentów ani synchronizować twarzy, dopóki ktoś nie sparuje jej ponownie.",
                                   icon="warning", parent=self):
            return
        self._run(lambda: self.family.revoke_device(device.id), self.devices_status, f"Odłączono stację „{device.name}”.")

    def _delete_family(self):
        credentials = self.family.connection.credentials
        if credentials is None or not self._is_owner():
            return
        dialog = ctk.CTkInputDialog(title="Usuń rodzinę",
                                    text=f"Tej operacji nie można cofnąć.\nAby potwierdzić, wpisz nazwę rodziny: {credentials.family_name}")
        confirmation = dialog.get_input()
        if confirmation is None:
            return

        def deleted(_):
            self.on_family_deleted(credentials.family_name)
            return False  # ekran zostaje zamknięty — bez komunikatu i odświeżania

        self._run(lambda: self.family.delete_family(confirmation), self.delete_status, "", deleted)
