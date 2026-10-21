import customtkinter as ctk

from app.renderers.overlay import draw_analysis
from app.services.camera_service import CameraService
from app.services.monitoring_service import CameraStatus, MonitoringService, MonitoringState
from app.views.components import (
    button,
    card,
    COLORS,
    VERDICT_STYLE,
    PageView,
    build_back_footer,
    build_header,
    clear_label_image,
    frame_to_ctk_image,
)

PREVIEW_SIZE = (400, 225)


class LivePreviewView(PageView):
    """Podgląd kamer. Analiza AI działa w tle (MonitoringService) — widok tylko wyświetla wyniki."""

    tick_interval_ms = 66  # ~15 FPS odświeżania podglądu

    def __init__(self, parent, on_back, camera_service: CameraService, monitoring: MonitoringService):
        super().__init__(parent)
        self.camera_service = camera_service
        self.monitoring = monitoring
        self.tiles: list[dict] = []

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        header = build_header(self, "Podgląd live", "Wczytywanie kamer…", icon_name="live")
        self.status_label = header.subtitle_label

        self.grid_container = ctk.CTkScrollableFrame(self, fg_color=COLORS["panel_alt"])
        self.grid_container.grid(row=1, column=0, sticky="nsew", padx=20, pady=8)
        self.grid_container.grid_columnconfigure((0, 1, 2), weight=1)

        build_back_footer(self, on_back, row=2)

    def refresh(self):
        for child in self.grid_container.winfo_children():
            child.destroy()
        self.tiles = []

        cameras = self.camera_service.list_cameras()
        if not cameras:
            ctk.CTkLabel(self.grid_container, text="Brak kamer do podglądu", text_color=COLORS["muted"]).grid(
                row=0, column=0, padx=20, pady=20, sticky="w"
            )
            return

        for index, camera in enumerate(cameras):
            tile = card(self.grid_container, corner_radius=16)
            tile.grid(row=index // 3, column=index % 3, padx=12, pady=12, sticky="nsew")
            tile.grid_columnconfigure(0, weight=1)

            ctk.CTkLabel(tile, text=camera.name, font=ctk.CTkFont(size=16, weight="bold"), text_color=COLORS["text"]).grid(
                row=0, column=0, padx=14, pady=(12, 4), sticky="w"
            )
            connection = ctk.CTkLabel(tile, text="", font=ctk.CTkFont(size=12))
            connection.grid(row=0, column=1, padx=14, pady=(12, 4), sticky="e")

            preview = ctk.CTkLabel(tile, text="brak obrazu", width=PREVIEW_SIZE[0], height=PREVIEW_SIZE[1],
                                   fg_color=COLORS["panel_alt"], text_color=COLORS["muted"])
            preview.grid(row=1, column=0, columnspan=2, padx=12, pady=4)

            verdict = ctk.CTkLabel(tile, text="", font=ctk.CTkFont(size=13, weight="bold"))
            verdict.grid(row=2, column=0, padx=14, pady=(4, 12), sticky="w")
            details = ctk.CTkLabel(tile, text="", text_color=COLORS["subtle"], font=ctk.CTkFont(size=12))
            details.grid(row=2, column=1, padx=14, pady=(4, 12), sticky="e")

            self.tiles.append({"camera": camera, "preview": preview, "verdict": verdict, "connection": connection, "details": details})

        self.tick()

    def tick(self):
        state = self.monitoring.state
        if state is MonitoringState.LOADING:
            message = self.monitoring.status_message or "Ładowanie modeli AI…"
            self.status_label.configure(text=f"{message} Podgląd pojawi się za chwilę.", text_color=COLORS["warn"])
        elif state is MonitoringState.ERROR:
            self.status_label.configure(text=f"Błąd monitoringu: {self.monitoring.error}", text_color=COLORS["danger_text"])
        else:
            self.status_label.configure(text=f"Aktywny podgląd: {len(self.tiles)} kamer", text_color=COLORS["ok_text"])

        for tile in self.tiles:
            self._update_tile(tile)

    def _update_tile(self, tile: dict):
        snapshot = self.monitoring.snapshot(tile["camera"].id)
        if snapshot is None or snapshot.status is not CameraStatus.ONLINE or snapshot.frame is None:
            status = snapshot.status if snapshot else None
            tile["connection"].configure(text=status.label if status else "—", text_color=COLORS["danger_text"])
            clear_label_image(tile["preview"], "offline" if status is CameraStatus.OFFLINE else "łączenie…")
            tile["verdict"].configure(text="")
            tile["details"].configure(text="")
            return

        tile["connection"].configure(text="● REC" if snapshot.recording else f"Online · {snapshot.fps:.0f} FPS",
                                     text_color=COLORS["danger"] if snapshot.recording else COLORS["ok"])

        output = draw_analysis(snapshot.frame, snapshot.analysis, snapshot.recording)
        image = frame_to_ctk_image(output, PREVIEW_SIZE)
        tile["preview"].configure(image=image, text="")
        tile["preview"].image = image

        analysis = snapshot.analysis
        if analysis is None:
            tile["verdict"].configure(text="ANALIZA…", text_color=COLORS["subtle"])
            tile["details"].configure(text="")
            return

        text, color = VERDICT_STYLE[analysis.verdict]
        tile["verdict"].configure(text=text, text_color=color)
        names = [face.name for face in analysis.faces if face.name]
        tile["details"].configure(text=", ".join(names) if names else ("AI aktywne" if analysis.ai_active else "AI wstrzymane"))
