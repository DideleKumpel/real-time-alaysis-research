import customtkinter as ctk

from app.bootstrap import AppContext
from app.models.incident import Incident
from app.views.camera_manager_view import CameraManagerView
from app.views.components import COLORS, PageView
from app.views.dashboard_view import DashboardView
from app.views.events_view import EventsView
from app.views.faces_view import FacesView
from app.views.live_preview_view import LivePreviewView
from app.views.login_view import LoginView
from app.views.register_view import RegisterView
from app.views.settings_view import SettingsView
from app.views.user_management_view import UserManagementView
from core.logger import get_logger

logger = get_logger(__name__)

ALERT_POLL_MS = 300
TOAST_HIDE_MS = 8000


class AlertToast(ctk.CTkFrame):
    """Powiadomienie o nowym incydencie w prawym górnym rogu okna."""

    def __init__(self, parent, on_open):
        super().__init__(parent, fg_color="#7f1d1d", corner_radius=14, border_width=2, border_color=COLORS["danger"])
        self.on_open = on_open
        self._hide_job = None
        self.title = ctk.CTkLabel(self, text="", font=ctk.CTkFont(size=15, weight="bold"), text_color="white")
        self.title.grid(row=0, column=0, columnspan=2, padx=16, pady=(12, 0), sticky="w")
        self.details = ctk.CTkLabel(self, text="", text_color="#fecaca")
        self.details.grid(row=1, column=0, columnspan=2, padx=16, pady=(0, 8), sticky="w")
        ctk.CTkButton(self, text="Zobacz", width=90, height=28, command=self._open, fg_color=COLORS["danger"],
                      hover_color="#dc2626").grid(row=2, column=0, padx=(16, 4), pady=(0, 12), sticky="w")
        ctk.CTkButton(self, text="Zamknij", width=90, height=28, command=self.hide, fg_color=COLORS["neutral"],
                      hover_color=COLORS["neutral_hover"]).grid(row=2, column=1, padx=4, pady=(0, 12), sticky="w")

    def show(self, incident: Incident, pending: int):
        self.title.configure(text=f"ALARM: {incident.reason.label}")
        extra = f" (+{pending - 1} kolejne)" if pending > 1 else ""
        self.details.configure(text=f"{incident.camera_name} · {incident.started_at:%H:%M:%S}{extra}")
        self.place(relx=1.0, x=-20, y=20, anchor="ne")
        self.lift()
        if self._hide_job is not None:
            self.after_cancel(self._hide_job)
        self._hide_job = self.after(TOAST_HIDE_MS, self.hide)

    def hide(self):
        self._hide_job = None
        self.place_forget()

    def _open(self):
        self.hide()
        self.on_open()


class GuardianApp(ctk.CTk):
    def __init__(self, context: AppContext):
        super().__init__()
        self.context = context
        self.title("Guardian Security")
        self.geometry("1360x880")
        self.minsize(1100, 720)
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)

        self.pages: dict[str, PageView] = {
            "login": LoginView(self, context.auth_service, self.on_login, self.show_register),
            "register": RegisterView(self, context.auth_service, self.show_login, self.on_login),
            "dashboard": DashboardView(
                self,
                context,
                navigate={
                    "cameras": lambda: self.show("cameras"),
                    "events": lambda: self.show("events"),
                    "users": lambda: self.show("users"),
                    "live": lambda: self.show("live"),
                    "faces": lambda: self.show("faces"),
                    "settings": lambda: self.show("settings"),
                },
                on_logout=self.logout,
            ),
            "cameras": CameraManagerView(self, self.show_dashboard, context.camera_service, context.monitoring_service, context.auth_service),
            "live": LivePreviewView(self, self.show_dashboard, context.camera_service, context.monitoring_service),
            "events": EventsView(self, self.show_dashboard, context.incident_service),
            "faces": FacesView(self, self.show_dashboard, context.face_service, context.user_service,
                               context.camera_service, context.monitoring_service),
            "users": UserManagementView(self, self.show_dashboard, context.user_service, context.auth_service),
            "settings": SettingsView(self, self.show_dashboard, context.settings_service, context.monitoring_service,
                                     context.auth_service),
        }
        for page in self.pages.values():
            page.grid(row=0, column=0, sticky="nsew")
            page.grid_remove()
        self.current_page: str | None = None

        self.toast = AlertToast(self, on_open=self._open_new_incidents)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        # Monitoring działa od startu aplikacji — niezależnie od zalogowanego użytkownika.
        context.monitoring_service.start()
        self.after(ALERT_POLL_MS, self._poll_alerts)

        if context.auth_service.has_users():
            self.show_login()
        else:
            self.show_register()

    # --- nawigacja -----------------------------------------------------------------

    def show(self, name: str):
        protected = name not in ("login", "register")
        if protected and self.context.auth_service.current_user is None:
            name = "login"

        if self.current_page is not None:
            previous = self.pages[self.current_page]
            previous.on_hide()
            previous.grid_remove()

        page = self.pages[name]
        page.grid()
        page.tkraise()
        self.current_page = name
        page.on_show()
        self.toast.lift()

    def show_login(self):
        self.show("login")

    def show_register(self):
        self.show("register")

    def show_dashboard(self):
        self.show("dashboard")

    def on_login(self, user):
        self.show_dashboard()

    def logout(self):
        self.context.auth_service.logout()
        self.show_login()

    # --- alerty -------------------------------------------------------------------

    def _poll_alerts(self):
        try:
            incidents = self.context.alert_service.drain()
            if incidents and self.context.auth_service.current_user is not None:
                self.toast.show(incidents[-1], len(incidents))
                if self.current_page in ("events", "dashboard"):
                    self.pages[self.current_page].refresh()
        except Exception:
            logger.exception("Błąd obsługi alertów")
        self.after(ALERT_POLL_MS, self._poll_alerts)

    def _open_new_incidents(self):
        events: EventsView = self.pages["events"]
        events.show_filter("Nowe")
        self.show("events")

    def _on_close(self):
        logger.info("Zamykanie aplikacji — kończenie nagrań…")
        try:
            self.context.shutdown()
        finally:
            self.destroy()
