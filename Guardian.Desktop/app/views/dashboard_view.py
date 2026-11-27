import customtkinter as ctk

from app.config import settings as config
from app.models.incident import IncidentStatus
from app.services.monitoring_service import CameraStatus, MonitoringState
from app.services.sync_service import SyncState
from app.views.components import COLORS, PageView, button, card, font, icon_badge
from app.views.theme import icon, logo

SYNC_COLORS = {
    SyncState.NOT_PAIRED: COLORS["subtle"],
    SyncState.CONNECTING: COLORS["warn"],
    SyncState.ONLINE: COLORS["ok"],
    SyncState.OFFLINE: COLORS["warn"],
    SyncState.REVOKED: COLORS["danger"],
}

MONITORING_LABELS = {
    MonitoringState.STOPPED: ("Monitoring zatrzymany", COLORS["subtle"]),
    MonitoringState.LOADING: ("Ładowanie modeli AI…", COLORS["warn"]),
    MonitoringState.RUNNING: ("Monitoring aktywny", COLORS["ok"]),
    MonitoringState.ERROR: ("Błąd monitoringu", COLORS["danger"]),
}


class DashboardView(PageView):
    tick_interval_ms = 1000

    def __init__(self, parent, context, navigate: dict, on_logout):
        super().__init__(parent)
        self.context = context
        self.on_logout = on_logout

        self.grid_columnconfigure((0, 1, 2), weight=1)

        header = card(self)
        header.grid(row=0, column=0, columnspan=3, sticky="ew", padx=20, pady=(20, 10))
        header.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(header, text="", image=logo(64)).grid(row=0, column=0, rowspan=3, padx=(20, 6), pady=16)
        ctk.CTkLabel(header, text="Guardian", font=font(26, bold=True), text_color=COLORS["text"]).grid(
            row=0, column=1, padx=12, pady=(16, 0), sticky="w"
        )
        self.user_label = ctk.CTkLabel(header, text="", text_color=COLORS["subtle"])
        self.user_label.grid(row=1, column=1, padx=12, sticky="w")
        self.sync_label = ctk.CTkLabel(header, text="", font=font(13), compound="left", padx=0)
        self.sync_label.grid(row=2, column=1, padx=12, pady=(2, 16), sticky="w")
        header_actions = ctk.CTkFrame(header, fg_color="transparent")
        header_actions.grid(row=0, column=2, rowspan=3, padx=20)
        # Tylko dla administratora (pokazywany w refresh()).
        self.family_button = button(header_actions, "Rodzina i stacja", navigate["family"], "secondary", "family", width=170)
        self.family_button.pack(side="left", padx=(0, 8))
        self.profile_button = button(header_actions, "Mój profil", navigate["profile"], "secondary", "person", width=140)
        self.profile_button.pack(side="left", padx=(0, 8))
        button(header_actions, "Wyloguj", self.on_logout, "secondary", "logout", width=130).pack(side="left")

        # Pasek stanu: trzy „chipy” z ikonami.
        status_bar = ctk.CTkFrame(self, fg_color="transparent")
        status_bar.grid(row=1, column=0, columnspan=3, sticky="ew", padx=20, pady=(0, 4))
        status_bar.grid_columnconfigure((0, 1, 2), weight=1, uniform="status")
        self.monitoring_label = self._status_chip(status_bar, 0)
        self.cameras_label = self._status_chip(status_bar, 1)
        self.incidents_label = self._status_chip(status_bar, 2)

        tiles = [
            ("Podgląd live", "Obraz z kamer z wynikami AI", navigate["live"], "live"),
            ("Zdarzenia", "Incydenty i nagrania", navigate["events"], "notifications"),
            ("Znane twarze", "Domownicy ignorowani przez system", navigate["faces"], "face"),
            ("Kamery", "Dodawanie i stan kamer", navigate["cameras"], "videocam"),
            ("Użytkownicy", "Członkowie rodziny i role", navigate["users"], "group"),
            ("Ustawienia", "Czułość, modele AI, automatyczne wylogowanie", navigate["settings"], "tune"),
        ]

        self.events_subtitle = None
        for index, (title, subtitle, command, icon_name) in enumerate(tiles):
            tile = card(self, height=168)
            tile.grid(row=index // 3 + 2, column=index % 3, padx=(20 if index % 3 == 0 else 8, 20 if index % 3 == 2 else 8),
                      pady=10, sticky="nsew")
            tile.grid_propagate(False)
            tile.grid_columnconfigure(1, weight=1)
            icon_badge(tile, icon_name, 48).grid(row=0, column=0, rowspan=2, padx=(18, 4), pady=(18, 0), sticky="n")
            ctk.CTkLabel(tile, text=title, font=font(19, bold=True), text_color=COLORS["text"]).grid(
                row=0, column=1, padx=12, pady=(18, 0), sticky="w")
            subtitle_label = ctk.CTkLabel(tile, text=subtitle, text_color=COLORS["subtle"], wraplength=230, justify="left")
            subtitle_label.grid(row=1, column=1, padx=12, sticky="nw")
            if title == "Zdarzenia":
                self.events_subtitle = subtitle_label
            button(tile, "Otwórz", command, "secondary", width=120, height=34).grid(
                row=2, column=0, columnspan=2, padx=18, pady=(10, 16), sticky="sw")
            tile.grid_rowconfigure(2, weight=1)
            # Cały kafelek jest klikalny.
            tile.bind("<Button-1>", lambda _e, c=command: c())

        self.grid_rowconfigure(4, weight=1)

    @staticmethod
    def _status_chip(parent, column: int) -> ctk.CTkLabel:
        chip = card(parent, corner_radius=12)
        chip.grid(row=0, column=column, sticky="ew", padx=(0 if column == 0 else 6, 0 if column == 2 else 6))
        label = ctk.CTkLabel(chip, text="", font=font(14, bold=True), compound="left", padx=0, anchor="w",
                             justify="left", wraplength=360)
        label.pack(fill="x", padx=14, pady=12)
        return label

    def refresh(self):
        user = self.context.auth_service.current_user
        credentials = self.context.connection.credentials
        if user is not None:
            family = f" · rodzina „{credentials.family_name}”, stacja „{credentials.device_name}”" if credentials else ""
            self.user_label.configure(text=f"Zalogowano: {user.full_name} ({user.role.label}){family}")
            if user.is_admin:
                self.family_button.pack(side="left", padx=(0, 8), before=self.profile_button)
            else:
                self.family_button.pack_forget()
        self.tick()

    def tick(self):
        monitoring = self.context.monitoring_service
        text, color = MONITORING_LABELS[monitoring.state]
        if monitoring.state is MonitoringState.ERROR and monitoring.error:
            text = f"{text}: {monitoring.error}"
        elif monitoring.state is MonitoringState.LOADING and monitoring.status_message:
            text = monitoring.status_message
        elif monitoring.state is MonitoringState.RUNNING:
            profile = self.context.settings_service.profile
            text = f"{text} · czułość {profile.level} ({profile.label}) · {config.FACE_MODEL}"
        self.monitoring_label.configure(text=f"  {text}", text_color=color, image=icon("shield", 20, color))

        cameras = self.context.camera_service.list_cameras()
        online = sum(1 for camera in cameras if monitoring.camera_status(camera.id) is CameraStatus.ONLINE)
        cameras_color = COLORS["ok"] if cameras and online == len(cameras) else COLORS["warn"] if cameras else COLORS["subtle"]
        self.cameras_label.configure(text=f"  Kamery online: {online}/{len(cameras)}", text_color=cameras_color,
                                     image=icon("videocam", 20, cameras_color))

        new_count = self.context.incident_service.count(IncidentStatus.NEW)
        incidents_color = COLORS["danger_text"] if new_count else COLORS["ok"]
        self.incidents_label.configure(
            text=f"  Nowe incydenty: {new_count}",
            text_color=incidents_color,
            image=icon("notifications_active" if new_count else "verified_user", 20, incidents_color),
        )
        sync = self.context.sync_service.status
        text = sync.state.label
        if sync.pending_incidents:
            text += f" · zdarzenia czekające na wysłanie: {sync.pending_incidents}"
        if sync.pending_changes:
            text += f" · zmiany w kolejce: {sync.pending_changes}"
        sync_color = SYNC_COLORS[sync.state]
        sync_icon = "cloud_done" if sync.state is SyncState.ONLINE else "sync" if sync.state is SyncState.CONNECTING else "cloud_off"
        self.sync_label.configure(text=f"  {text}", text_color=sync_color, image=icon(sync_icon, 16, sync_color))

        if self.events_subtitle is not None:
            self.events_subtitle.configure(text=f"Incydenty i nagrania — nowe: {new_count}")
