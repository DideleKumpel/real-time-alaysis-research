from tkinter import messagebox

import customtkinter as ctk

from app.services.auth_service import ApiAuthService as AuthService
from app.services.camera_service import CameraService
from app.services.monitoring_service import CameraStatus, MonitoringService
from app.views.components import COLORS, PageView, build_back_footer, build_header

STATUS_COLORS = {
    CameraStatus.ONLINE: COLORS["ok"],
    CameraStatus.CONNECTING: COLORS["warn"],
    CameraStatus.OFFLINE: "#f87171",
}


class CameraManagerView(PageView):
    tick_interval_ms = 1000

    def __init__(self, parent, on_back, camera_service: CameraService, monitoring: MonitoringService, auth_service: AuthService):
        super().__init__(parent)
        self.camera_service = camera_service
        self.monitoring = monitoring
        self.auth_service = auth_service
        self._status_widgets: dict[str, ctk.CTkButton] = {}

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(4, weight=1)

        build_header(self, "Zarządzanie kamerami", "Kamery podłączone do tego komputera. Monitoring uruchamia się automatycznie.")

        self.form = ctk.CTkFrame(self, fg_color=COLORS["panel"], corner_radius=16)
        self.form.grid(row=1, column=0, sticky="ew", padx=20, pady=8)
        self.form.grid_columnconfigure((0, 1, 2), weight=1)

        ctk.CTkLabel(self.form, text="Nazwa kamery", text_color="#e2e8f0").grid(row=0, column=0, padx=12, pady=(18, 6), sticky="w")
        self.name_entry = ctk.CTkEntry(self.form, placeholder_text="np. Kamera garaż")
        self.name_entry.grid(row=1, column=0, padx=12, pady=(0, 12), sticky="ew")

        ctk.CTkLabel(self.form, text="Typ źródła", text_color="#e2e8f0").grid(row=0, column=1, padx=12, pady=(18, 6), sticky="w")
        self.source_type = ctk.CTkOptionMenu(self.form, values=["index", "url"], width=180)
        self.source_type.set("index")
        self.source_type.grid(row=1, column=1, padx=12, pady=(0, 12), sticky="ew")

        ctk.CTkLabel(self.form, text="Źródło / numer kamery", text_color="#e2e8f0").grid(row=0, column=2, padx=12, pady=(18, 6), sticky="w")
        self.source_entry = ctk.CTkEntry(self.form, placeholder_text="USB: 0, 1, 2  |  URL: rtsp://...")
        self.source_entry.grid(row=1, column=2, padx=12, pady=(0, 12), sticky="ew")

        ctk.CTkLabel(
            self.form,
            text="Dla kamery USB wpisz index urządzenia, np. 0, 1, 2. Dla streamingu wpisz URL, np. rtsp://192.168.0.10:8554/stream",
            text_color="#93c5fd",
            justify="left",
            wraplength=700,
        ).grid(row=2, column=0, columnspan=2, padx=12, pady=(0, 14), sticky="w")

        ctk.CTkButton(
            self.form, text="Dodaj kamerę", command=self.add_camera, width=200, height=38,
            fg_color="#16a34a", hover_color="#15803d",
        ).grid(row=2, column=2, padx=12, pady=(0, 14), sticky="e")

        self.status_banner = ctk.CTkLabel(self, text="", text_color=COLORS["ok_text"])
        self.status_banner.grid(row=3, column=0, sticky="w", padx=24, pady=(4, 0))

        self.list_container = ctk.CTkScrollableFrame(self, fg_color=COLORS["panel_alt"])
        self.list_container.grid(row=4, column=0, padx=20, pady=8, sticky="nsew")

        build_back_footer(self, on_back, row=5)

    def _is_admin(self) -> bool:
        user = self.auth_service.current_user
        return user is not None and user.is_admin

    def refresh(self):
        if self._is_admin():
            self.form.grid()
        else:
            self.form.grid_remove()
            self.status_banner.configure(text="Tylko administrator może dodawać i usuwać kamery.", text_color=COLORS["subtle"])

        for child in self.list_container.winfo_children():
            child.destroy()
        self._status_widgets.clear()

        cameras = self.camera_service.list_cameras()
        if not cameras:
            ctk.CTkLabel(self.list_container, text="Brak dodanych kamer.", text_color=COLORS["muted"]).pack(padx=16, pady=20, anchor="w")
            return

        for camera in cameras:
            row = ctk.CTkFrame(self.list_container, fg_color=COLORS["panel"], corner_radius=12)
            row.pack(fill="x", padx=12, pady=8)
            row.grid_columnconfigure((0, 1, 2), weight=1)

            ctk.CTkLabel(row, text=camera.name, font=ctk.CTkFont(size=16, weight="bold"), text_color=COLORS["text"]).grid(
                row=0, column=0, padx=12, pady=12, sticky="w"
            )
            ctk.CTkLabel(row, text=f"{camera.id} · źródło: {camera.source}", text_color=COLORS["muted"]).grid(
                row=0, column=1, padx=12, pady=12, sticky="w"
            )
            ctk.CTkLabel(row, text="USB" if camera.source_type == "index" else "Stream", text_color=COLORS["muted"]).grid(
                row=0, column=2, padx=12, pady=12, sticky="w"
            )
            status = ctk.CTkButton(row, text="—", width=110, height=28, state="disabled", text_color_disabled="white")
            status.grid(row=0, column=3, padx=(6, 12), pady=12, sticky="e")
            self._status_widgets[camera.id] = status

            if self._is_admin():
                ctk.CTkButton(
                    row, text="Usuń", width=90, height=28, fg_color=COLORS["danger"], hover_color="#dc2626",
                    command=lambda cam=camera: self.remove_camera(cam.id, cam.name),
                ).grid(row=0, column=4, padx=(6, 12), pady=12, sticky="e")

        self.tick()

    def tick(self):
        for camera_id, widget in self._status_widgets.items():
            status = self.monitoring.camera_status(camera_id)
            if status is None:
                widget.configure(text="Nie monitorowana", fg_color=COLORS["neutral"])
            else:
                widget.configure(text=status.label, fg_color=STATUS_COLORS[status])

    def add_camera(self):
        try:
            camera = self.camera_service.add_camera(self.name_entry.get(), self.source_entry.get(), self.source_type.get())
        except ValueError as exc:
            self.status_banner.configure(text=str(exc), text_color=COLORS["danger_text"])
            return

        self.name_entry.delete(0, "end")
        self.source_entry.delete(0, "end")
        self.monitoring.sync_cameras()
        self.refresh()
        self.status_banner.configure(text=f"Dodano kamerę: {camera.name}", text_color=COLORS["ok_text"])

    def remove_camera(self, camera_id: str, name: str):
        if not messagebox.askyesno("Usuń kamerę", f"Usunąć kamerę „{name}”?", parent=self):
            return
        if self.camera_service.remove_camera(camera_id):
            self.monitoring.sync_cameras()
            self.status_banner.configure(text="Kamera została usunięta.", text_color=COLORS["ok_text"])
        self.refresh()
