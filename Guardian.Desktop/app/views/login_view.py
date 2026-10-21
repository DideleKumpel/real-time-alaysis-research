import customtkinter as ctk

from app.api.connection import ApiConnection
from app.services.auth_service import ApiAuthService, AuthError
from app.views.components import COLORS, PageView, PasswordEntry, button, card, clear_label_image, font, run_in_background
from app.views.theme import icon, logo


class LoginView(PageView):
    """Logowanie kontem z Guardian.API (członek rodziny, do której należy ta stacja)."""

    def __init__(self, parent, auth_service: ApiAuthService, connection: ApiConnection, on_success):
        super().__init__(parent)
        self.auth_service = auth_service
        self.connection = connection
        self.on_success = on_success
        self._busy = False

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure((0, 5), weight=1)

        ctk.CTkLabel(self, text="", image=logo(96)).grid(row=1, column=0, pady=(0, 6))
        ctk.CTkLabel(self, text="Guardian", font=font(30, bold=True), text_color=COLORS["text"]).grid(row=2, column=0)
        ctk.CTkLabel(self, text="Domowy monitoring z rozpoznawaniem twarzy", text_color=COLORS["subtle"]).grid(
            row=3, column=0, pady=(0, 16))

        card_frame = card(self, width=440)
        card_frame.grid(row=4, column=0, padx=20, pady=10)
        card_frame.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(card_frame, text="Zaloguj się", font=font(20, bold=True), text_color=COLORS["text"]).grid(
            row=0, column=0, padx=30, pady=(24, 0), sticky="w"
        )
        self.station_label = ctk.CTkLabel(card_frame, text="", text_color=COLORS["subtle"], wraplength=360, justify="left",
                                          image=icon("server", 16, COLORS["subtle"]), compound="left")
        self.station_label.grid(row=1, column=0, padx=30, pady=(2, 10), sticky="w")

        self.email_entry = ctk.CTkEntry(card_frame, width=360, height=42, placeholder_text="E-mail konta Guardian")
        self.email_entry.grid(row=2, column=0, padx=30, pady=(4, 10))
        self.email_entry.bind("<Return>", lambda event: self.password_entry.focus_set())

        self.password_entry = PasswordEntry(card_frame, width=360, height=42, placeholder_text="Hasło")
        self.password_entry.grid(row=3, column=0, padx=30, pady=(0, 8))
        self.password_entry.bind("<Return>", lambda event: self._handle_login())

        self.status_label = ctk.CTkLabel(card_frame, text="", text_color=COLORS["danger_text"], anchor="w", wraplength=340,
                                         justify="left", compound="left")
        self.status_label.grid(row=4, column=0, padx=30, sticky="w")

        self.login_button = button(card_frame, "Zaloguj", self._handle_login, "primary", "login", width=360, height=44)
        self.login_button.grid(row=5, column=0, padx=30, pady=(10, 14))

        ctk.CTkLabel(
            card_frame,
            text="Konta domowników zakłada administrator (ekran „Użytkownicy”) albo zaprasza je kodem.\n"
                 "Monitoring działa także bez logowania.",
            text_color=COLORS["faint"],
            wraplength=360,
            justify="left",
            font=font(12),
        ).grid(row=6, column=0, padx=30, pady=(0, 22), sticky="w")

    def refresh(self):
        self.password_entry.delete(0, "end")
        self.password_entry.hide_password()
        self._error("")
        credentials = self.connection.credentials
        if credentials is not None:
            self.station_label.configure(text=f"Stacja „{credentials.device_name}” · rodzina „{credentials.family_name}”")
        self.email_entry.focus_set()

    def _handle_login(self):
        if self._busy:
            return
        email = self.email_entry.get().strip()
        password = self.password_entry.get()
        if not email or not password:
            self._error("Wprowadź e-mail i hasło.")
            return

        self._busy = True
        self.login_button.configure(state="disabled", text="Logowanie…")
        self._error("")

        def done(user, error):
            self._busy = False
            self.login_button.configure(state="normal", text="Zaloguj")
            if isinstance(error, AuthError):
                self._error(str(error))
            elif error is not None:
                self._error(f"Nieoczekiwany błąd: {error}")
            else:
                self.password_entry.delete(0, "end")
                self.on_success(user)

        run_in_background(self, lambda: self.auth_service.login(email, password), done)

    def show_notice(self, text: str):
        """Informacja na ekranie logowania (np. o automatycznym wylogowaniu)."""
        self.status_label.configure(text=f"  {text}", text_color=COLORS["warn_text"], image=icon("schedule", 16, COLORS["warn_text"]))

    def _error(self, text: str):
        if text:
            self.status_label.configure(text=f"  {text}", text_color=COLORS["danger_text"], image=icon("error", 16, COLORS["danger_text"]))
        else:
            clear_label_image(self.status_label)
