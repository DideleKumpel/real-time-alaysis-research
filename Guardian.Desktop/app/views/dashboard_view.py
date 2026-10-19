import customtkinter as ctk

from app.models.incident import IncidentStatus
from app.services.monitoring_service import CameraStatus, MonitoringState
from app.services.sync_service import SyncState
from app.views.components import COLORS, PageView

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

        header = ctk.CTkFrame(self, fg_color=COLORS["panel"], corner_radius=16)
        header.grid(row=0, column=0, columnspan=3, sticky="ew", padx=20, pady=(20, 10))
        header.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(header, text="Panel główny", font=ctk.CTkFont(size=26, weight="bold"), text_color=COLORS["text"]).grid(
            row=0, column=0, padx=20, pady=(18, 4), sticky="w"
        )
        self.user_label = ctk.CTkLabel(header, text="", text_color=COLORS["muted"])
        self.user_label.grid(row=1, column=0, padx=20, pady=(0, 4), sticky="w")
        self.sync_label = ctk.CTkLabel(header, text="", font=ctk.CTkFont(size=13))
        self.sync_label.grid(row=2, column=0, padx=20, pady=(0, 18), sticky="w")
        ctk.CTkButton(
            header, text="Wyloguj", width=120, height=34, command=self.on_logout,
            fg_color=COLORS["neutral"], hover_color=COLORS["neutral_hover"],
        ).grid(row=0, column=1, rowspan=3, padx=20)

        status_bar = ctk.CTkFrame(self, fg_color=COLORS["panel_alt"], corner_radius=12)
        status_bar.grid(row=1, column=0, columnspan=3, sticky="ew", padx=20, pady=(0, 6))
        status_bar.grid_columnconfigure((0, 1, 2), weight=1)
        self.monitoring_label = ctk.CTkLabel(status_bar, text="", font=ctk.CTkFont(size=14, weight="bold"))
        self.monitoring_label.grid(row=0, column=0, padx=18, pady=12, sticky="w")
        self.cameras_label = ctk.CTkLabel(status_bar, text="", text_color=COLORS["muted"])
        self.cameras_label.grid(row=0, column=1, padx=18, pady=12)
        self.incidents_label = ctk.CTkLabel(status_bar, text="", font=ctk.CTkFont(size=14, weight="bold"))
        self.incidents_label.grid(row=0, column=2, padx=18, pady=12, sticky="e")

        cards = [
            ("Live View", "Podgląd kamer z wynikami AI", navigate["live"], "#7c3aed"),
            ("Zdarzenia", "Incydenty i nagrania", navigate["events"], "#ea580c"),
            ("Znane twarze", "Domownicy ignorowani przez system", navigate["faces"], "#0ea5e9"),
            ("Kamery", "Dodawanie i stan kamer", navigate["cameras"], "#2563eb"),
            ("Użytkownicy", "Członkowie rodziny i role", navigate["users"], "#16a34a"),
            ("Ustawienia", "Czułość 1–5 i wybór modeli AI", navigate["settings"], "#64748b"),
        ]

        self.events_subtitle = None
        for index, (title, subtitle, command, color) in enumerate(cards):
            tile = ctk.CTkFrame(self, width=240, height=170, corner_radius=18, fg_color=COLORS["panel"])
            tile.grid(row=index // 3 + 2, column=index % 3, padx=18, pady=15, sticky="nsew")
            tile.grid_propagate(False)

            ctk.CTkLabel(tile, text=title, font=ctk.CTkFont(size=20, weight="bold"), text_color=COLORS["text"]).place(x=18, y=18)
            subtitle_label = ctk.CTkLabel(tile, text=subtitle, text_color=COLORS["muted"], wraplength=220, justify="left")
            subtitle_label.place(x=18, y=60)
            if title == "Zdarzenia":
                self.events_subtitle = subtitle_label
            ctk.CTkButton(tile, text="Otwórz", width=180, height=36, command=command, fg_color=color, hover_color=color).place(
                x=18, y=118
            )

        self.grid_rowconfigure(4, weight=1)

    def refresh(self):
        user = self.context.auth_service.current_user
        credentials = self.context.connection.credentials
        if user is not None:
            family = f" · rodzina „{credentials.family_name}”, stacja „{credentials.device_name}”" if credentials else ""
            self.user_label.configure(text=f"Zalogowano: {user.full_name} ({user.role.label}){family}")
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
            text = f"{text} · czułość {profile.level} ({profile.label}) · {self.context.settings_service.current.face_model}"
        self.monitoring_label.configure(text=text, text_color=color)

        cameras = self.context.camera_service.list_cameras()
        online = sum(1 for camera in cameras if monitoring.camera_status(camera.id) is CameraStatus.ONLINE)
        self.cameras_label.configure(text=f"Kamery online: {online}/{len(cameras)}")

        new_count = self.context.incident_service.count(IncidentStatus.NEW)
        self.incidents_label.configure(
            text=f"Nowe incydenty: {new_count}",
            text_color=COLORS["danger"] if new_count else COLORS["ok"],
        )
        sync = self.context.sync_service.status
        text = sync.state.label
        if sync.pending_incidents:
            text += f" · zdarzenia czekające na wysłanie: {sync.pending_incidents}"
        if sync.pending_changes:
            text += f" · zmiany w kolejce: {sync.pending_changes}"
        self.sync_label.configure(text=text, text_color=SYNC_COLORS[sync.state])

        if self.events_subtitle is not None:
            self.events_subtitle.configure(text=f"Incydenty i nagrania — nowe: {new_count}")
