from tkinter import messagebox

import customtkinter as ctk

from app.bootstrap import AppContext
from app.models.incident import Incident
from app.services.sync_service import SyncState
from app.views.camera_manager_view import CameraManagerView
from app.views.components import COLORS, PageView, button, font, run_in_background
from app.views.theme import icon, set_window_icon
from app.views.dashboard_view import DashboardView
from app.views.events_view import EventsView
from app.views.faces_view import FacesView
from app.views.family_view import FamilyView
from app.views.live_preview_view import LivePreviewView
from app.views.login_view import LoginView
from app.views.profile_view import ProfileView
from app.views.settings_view import SettingsView
from app.views.setup_wizard_view import SetupWizardView
from app.views.user_management_view import UserManagementView
from core.logger import get_logger

logger = get_logger(__name__)

ALERT_POLL_MS = 300
SYNC_POLL_MS = 2000
IDLE_POLL_MS = 1000
ACTIVITY_EVENTS = ("<Motion>", "<ButtonPress>", "<KeyPress>", "<MouseWheel>")
IDLE_LOGOUT_MESSAGE = "Wylogowano automatycznie po {minutes} min bez aktywności. Monitoring kamer działa dalej."
TOAST_HIDE_MS = 8000
PUBLIC_PAGES = ("login", "setup")
REVOKED_MESSAGE = "Stacja została odłączona od rodziny (lub wymieniono jej klucz) — sparuj ją ponownie. Dane lokalne zostały zachowane."


class AlertToast(ctk.CTkFrame):
    """Powiadomienie o nowym incydencie w prawym górnym rogu okna."""

    def __init__(self, parent, on_open):
        super().__init__(parent, fg_color=COLORS["danger_soft"], corner_radius=16, border_width=1,
                         border_color=COLORS["danger"])
        self.on_open = on_open
        self._hide_job = None
        ctk.CTkLabel(self, text="", image=icon("notifications_active", 26, COLORS["danger_text"])).grid(
            row=0, column=0, rowspan=2, padx=(16, 4), pady=(12, 0), sticky="n")
        self.title = ctk.CTkLabel(self, text="", font=font(15, bold=True), text_color=COLORS["text"])
        self.title.grid(row=0, column=1, columnspan=2, padx=(8, 16), pady=(12, 0), sticky="w")
        self.details = ctk.CTkLabel(self, text="", text_color=COLORS["danger_text"])
        self.details.grid(row=1, column=1, columnspan=2, padx=(8, 16), pady=(0, 8), sticky="w")
        button(self, "Zobacz", self._open, "danger", "play", width=110, height=32).grid(
            row=2, column=1, padx=(8, 4), pady=(0, 12), sticky="w")
        button(self, "Zamknij", self.hide, "secondary", width=100, height=32).grid(
            row=2, column=2, padx=(4, 16), pady=(0, 12), sticky="w")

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


def format_countdown(seconds: float) -> str:
    seconds = max(0, int(seconds + 0.999))  # w górę: „0:01”, a nie „0:00”, dopóki zostało coś czasu
    return f"{seconds // 60}:{seconds % 60:02d}"


class IdleCountdown(ctk.CTkFrame):
    """Stały licznik w prawym dolnym rogu każdego ekranu: za ile nastąpi automatyczne wylogowanie.
    Każdy ruch myszą lub klawisz liczy czas od nowa."""

    def __init__(self, parent):
        super().__init__(parent, fg_color=COLORS["panel"], corner_radius=12, border_width=1, border_color=COLORS["stroke"])
        self.label = ctk.CTkLabel(self, text="", font=font(13), compound="left", padx=0)
        self.label.pack(padx=12, pady=6)
        self._shown = False
        self._warn: bool | None = None

    def show(self, seconds_left: float, warn: bool):
        color = COLORS["warn_text"] if warn else COLORS["subtle"]
        self.label.configure(text=f"  Wylogowanie za {format_countdown(seconds_left)}", text_color=color)
        if warn != self._warn:
            self.label.configure(image=icon("schedule", 16, color))
            self.configure(border_color=COLORS["warn"] if warn else COLORS["stroke"])
            self._warn = warn
        if not self._shown:
            self.place(relx=1.0, rely=1.0, x=-24, y=-24, anchor="se")
            self._shown = True
        self.lift()

    def hide(self):
        if self._shown:
            self.place_forget()
            self._shown = False


class IdleWarning(ctk.CTkFrame):
    """Ostrzeżenie przed automatycznym wylogowaniem (na dole okna, z odliczaniem)."""

    def __init__(self, parent, on_stay):
        super().__init__(parent, fg_color=COLORS["warn_soft"], corner_radius=14, border_width=1, border_color=COLORS["warn"])
        ctk.CTkLabel(self, text="", image=icon("schedule", 22, COLORS["warn_text"])).grid(row=0, column=0, padx=(16, 6), pady=12)
        self.label = ctk.CTkLabel(self, text="", text_color=COLORS["warn_text"], font=font(14, bold=True))
        self.label.grid(row=0, column=1, padx=6, pady=12)
        button(self, "Pozostań zalogowany", on_stay, "secondary", width=190, height=32).grid(row=0, column=2, padx=(6, 16), pady=12)
        self._shown = False

    def show(self, seconds: int):
        self.label.configure(text=f"Brak aktywności — wylogowanie za {seconds} s")
        if not self._shown:
            self.place(relx=0.5, rely=1.0, y=-24, anchor="s")
            self.lift()
            self._shown = True

    def hide(self):
        if self._shown:
            self.place_forget()
            self._shown = False


class GuardianApp(ctk.CTk):
    def __init__(self, context: AppContext):
        super().__init__()
        self.context = context
        self.title("Guardian Security")
        self.geometry("1360x880")
        self.minsize(1100, 720)
        set_window_icon(self)

        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)

        self.wizard = SetupWizardView(self, context.setup_service, context.connection.base_url, self.on_login)
        self.pages: dict[str, PageView] = {
            "setup": self.wizard,
            "login": LoginView(self, context.auth_service, context.connection, self.on_login),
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
                    "profile": lambda: self.show("profile"),
                    "family": lambda: self.show("family"),
                },
                on_logout=self.logout,
            ),
            "cameras": CameraManagerView(self, self.show_dashboard, context.camera_service, context.monitoring_service, context.auth_service),
            "live": LivePreviewView(self, self.show_dashboard, context.camera_service, context.monitoring_service),
            "events": EventsView(self, self.show_dashboard, context.incident_service, context.auth_service),
            "faces": FacesView(self, self.show_dashboard, context.face_service, context.family_face_service,
                               context.user_service, context.auth_service, context.camera_service, context.monitoring_service),
            "users": UserManagementView(self, self.show_dashboard, context.user_service, context.auth_service),
            "profile": ProfileView(self, self.show_dashboard, context.profile_service, context.auth_service,
                                   on_session_lost=lambda notice: self.logout(notice)),
            "family": FamilyView(self, self.show_dashboard, context.family_service, context.auth_service,
                                 server_url=lambda: context.connection.base_url,
                                 sync_status=lambda: context.sync_service.status.state.label,
                                 on_family_deleted=self._handle_family_deleted),
            "settings": SettingsView(self, self.show_dashboard, context.settings_service, context.monitoring_service,
                                     context.auth_service, context.idle_logout),
        }
        for page in self.pages.values():
            page.grid(row=0, column=0, sticky="nsew")
            page.grid_remove()
        self.current_page: str | None = None
        self._revoked_handled = False

        self.toast = AlertToast(self, on_open=self._open_new_incidents)
        self.idle_warning = IdleWarning(self, on_stay=self._on_activity)
        self.idle_countdown = IdleCountdown(self)
        # Aktywność w oknie (mysz, klawiatura) zeruje licznik automatycznego wylogowania.
        for sequence in ACTIVITY_EVENTS:
            self.bind_all(sequence, self._on_activity, add="+")
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        # Monitoring działa od startu aplikacji — niezależnie od zalogowanego użytkownika i połączenia z API.
        context.monitoring_service.start()
        context.sync_service.start()
        self.after(ALERT_POLL_MS, self._poll_alerts)
        self.after(SYNC_POLL_MS, self._poll_sync)
        self.after(IDLE_POLL_MS, self._poll_idle)

        if context.connection.is_paired:
            self.show_login()
        else:
            self.wizard.start()
            self.show("setup")

    # --- nawigacja -----------------------------------------------------------------

    def show(self, name: str):
        if name not in PUBLIC_PAGES and self.context.auth_service.current_user is None:
            name = "login" if self.context.connection.is_paired else "setup"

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

    def show_dashboard(self):
        self.show("dashboard")

    def on_login(self, user):
        self.context.idle_logout.touch()
        self.show_dashboard()

    def logout(self, notice: str | None = None):
        auth = self.context.auth_service
        user = auth.current_user
        auth.current_user = None  # ekrany od razu niedostępne; token unieważniany w tle
        self.idle_warning.hide()
        self.idle_countdown.hide()
        self.show_login()
        if notice:
            self.pages["login"].show_notice(notice)
        if user is not None:
            run_in_background(self, auth.logout, lambda *_: None)

    # --- automatyczne wylogowanie -----------------------------------------------------

    def _on_activity(self, _event=None):
        idle = self.context.idle_logout
        idle.touch()
        self.idle_warning.hide()
        if self.idle_countdown._shown:
            self.idle_countdown.show(idle.seconds_left(), warn=False)

    def _poll_idle(self):
        try:
            idle = self.context.idle_logout
            if self.context.auth_service.current_user is None or self.current_page in PUBLIC_PAGES:
                self.idle_warning.hide()
                self.idle_countdown.hide()
            elif idle.is_expired():
                logger.info("Automatyczne wylogowanie po %s min bezczynności", idle.minutes)
                self.logout(IDLE_LOGOUT_MESSAGE.format(minutes=idle.minutes))
            else:
                warn = idle.should_warn()
                self.idle_countdown.show(idle.seconds_left(), warn)
                if warn:
                    self.idle_warning.show(int(idle.seconds_left()) + 1)
                else:
                    self.idle_warning.hide()
        except Exception:
            logger.exception("Błąd sprawdzania bezczynności")
        self.after(IDLE_POLL_MS, self._poll_idle)

    # --- alerty i stan połączenia ---------------------------------------------------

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

    def _poll_sync(self):
        try:
            if self.context.sync_service.status.state is SyncState.REVOKED and not self._revoked_handled:
                self._handle_revoked()
        except Exception:
            logger.exception("Błąd sprawdzania stanu synchronizacji")
        self.after(SYNC_POLL_MS, self._poll_sync)

    def _handle_revoked(self):
        """Odłączona stacja: klucz jest bezużyteczny — powrót do kreatora (dane lokalne zostają)."""
        self._revoked_handled = True
        context = self.context
        context.auth_service.current_user = None
        context.connection.forget_device()
        context.sync_service.reset()
        self.wizard.start(notice=REVOKED_MESSAGE)
        self.show("setup")
        messagebox.showwarning("Stacja odłączona", REVOKED_MESSAGE, parent=self)
        self._revoked_handled = False  # po ponownym sparowaniu kolejne odłączenie też zostanie obsłużone

    def _handle_family_deleted(self, family_name: str):
        """Rodzina usunięta przez właściciela: klucz stacji już nie działa — kreator od nowa (dane lokalne zostają)."""
        context = self.context
        notice = (f"Rodzina „{family_name}” została usunięta. Utwórz nową rodzinę albo dołącz stację do innej. "
                  "Dane lokalne zostały zachowane.")
        context.auth_service.logout()
        context.connection.forget_device()
        context.sync_service.reset()
        self.idle_warning.hide()
        self.idle_countdown.hide()
        self.wizard.start(notice=notice)
        self.show("setup")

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
