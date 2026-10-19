import customtkinter as ctk

from app.api.connection import ApiConnection
from app.services.auth_service import ApiAuthService, AuthError
from app.views.components import COLORS, PageView, run_in_background


class LoginView(PageView):
    """Logowanie kontem z Guardian.API (członek rodziny, do której należy ta stacja)."""

    def __init__(self, parent, auth_service: ApiAuthService, connection: ApiConnection, on_success):
        super().__init__(parent)
        self.auth_service = auth_service
        self.connection = connection
        self.on_success = on_success
        self._busy = False

        self.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            self, text="Guardian Security", font=ctk.CTkFont(size=28, weight="bold"), text_color="#e2e8f0"
        ).grid(row=0, column=0, pady=(40, 10))

        card = ctk.CTkFrame(self, width=420, height=430, corner_radius=18, fg_color=COLORS["panel"])
        card.grid(row=1, column=0, padx=20, pady=10)
        card.grid_propagate(False)
        card.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(card, text="Logowanie", font=ctk.CTkFont(size=24, weight="bold"), text_color=COLORS["text"]).grid(
            row=0, column=0, pady=(25, 2)
        )
        self.station_label = ctk.CTkLabel(card, text="", text_color=COLORS["subtle"], wraplength=340)
        self.station_label.grid(row=1, column=0, padx=30, pady=(0, 6))

        ctk.CTkLabel(card, text="E-mail", text_color=COLORS["muted"]).grid(row=2, column=0, sticky="w", padx=30, pady=(10, 2))
        self.email_entry = ctk.CTkEntry(card, width=320, placeholder_text="adres e-mail konta Guardian")
        self.email_entry.grid(row=3, column=0, padx=30, pady=(0, 12))
        self.email_entry.bind("<Return>", lambda event: self.password_entry.focus_set())

        ctk.CTkLabel(card, text="Hasło", text_color=COLORS["muted"]).grid(row=4, column=0, sticky="w", padx=30, pady=(8, 2))
        self.password_entry = ctk.CTkEntry(card, width=320, show="*", placeholder_text="wpisz hasło")
        self.password_entry.grid(row=5, column=0, padx=30, pady=(0, 18))
        self.password_entry.bind("<Return>", lambda event: self._handle_login())

        self.status_label = ctk.CTkLabel(card, text="", text_color=COLORS["warn"], anchor="w", wraplength=320)
        self.status_label.grid(row=6, column=0, padx=30, sticky="w")

        self.login_button = ctk.CTkButton(
            card,
            text="Zaloguj",
            width=320,
            height=42,
            command=self._handle_login,
            fg_color=COLORS["primary"],
            hover_color=COLORS["primary_hover"],
        )
        self.login_button.grid(row=7, column=0, padx=30, pady=(18, 10))

        ctk.CTkLabel(
            card,
            text="Konta domowników zakłada administrator (ekran „Użytkownicy”) albo zaprasza je kodem.\n"
                 "Monitoring działa także bez logowania.",
            text_color=COLORS["subtle"],
            wraplength=340,
            font=ctk.CTkFont(size=12),
        ).grid(row=8, column=0, padx=30, pady=(0, 20))

    def refresh(self):
        self.password_entry.delete(0, "end")
        self.status_label.configure(text="")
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
            self.status_label.configure(text="Wprowadź e-mail i hasło.")
            return

        self._busy = True
        self.login_button.configure(state="disabled", text="Logowanie…")
        self.status_label.configure(text="")

        def done(user, error):
            self._busy = False
            self.login_button.configure(state="normal", text="Zaloguj")
            if isinstance(error, AuthError):
                self.status_label.configure(text=str(error))
            elif error is not None:
                self.status_label.configure(text=f"Nieoczekiwany błąd: {error}")
            else:
                self.password_entry.delete(0, "end")
                self.on_success(user)

        run_in_background(self, lambda: self.auth_service.login(email, password), done)
