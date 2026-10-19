import customtkinter as ctk

from app.services.auth_service import AuthError, AuthService
from app.views.components import COLORS, PageView


class LoginView(PageView):
    def __init__(self, parent, auth_service: AuthService, on_success, on_register):
        super().__init__(parent)
        self.auth_service = auth_service
        self.on_success = on_success
        self.on_register = on_register

        self.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            self, text="Guardian Security", font=ctk.CTkFont(size=28, weight="bold"), text_color="#e2e8f0"
        ).grid(row=0, column=0, pady=(40, 10))

        card = ctk.CTkFrame(self, width=420, height=440, corner_radius=18, fg_color=COLORS["panel"])
        card.grid(row=1, column=0, padx=20, pady=10)
        card.grid_propagate(False)
        card.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(card, text="Logowanie", font=ctk.CTkFont(size=24, weight="bold"), text_color=COLORS["text"]).grid(
            row=0, column=0, pady=(25, 10)
        )

        ctk.CTkLabel(card, text="Login", text_color=COLORS["muted"]).grid(row=1, column=0, sticky="w", padx=30, pady=(10, 2))
        self.login_entry = ctk.CTkEntry(card, width=320, placeholder_text="wpisz login")
        self.login_entry.grid(row=2, column=0, padx=30, pady=(0, 12))
        self.login_entry.bind("<Return>", lambda event: self.password_entry.focus_set())

        ctk.CTkLabel(card, text="Hasło", text_color=COLORS["muted"]).grid(row=3, column=0, sticky="w", padx=30, pady=(8, 2))
        self.password_entry = ctk.CTkEntry(card, width=320, show="*", placeholder_text="wpisz hasło")
        self.password_entry.grid(row=4, column=0, padx=30, pady=(0, 18))
        self.password_entry.bind("<Return>", lambda event: self._handle_login())

        self.status_label = ctk.CTkLabel(card, text="", text_color=COLORS["warn"], anchor="w", wraplength=320)
        self.status_label.grid(row=5, column=0, padx=30, sticky="w")

        ctk.CTkButton(
            card,
            text="Zaloguj",
            width=320,
            height=42,
            command=self._handle_login,
            fg_color=COLORS["primary"],
            hover_color=COLORS["primary_hover"],
        ).grid(row=6, column=0, padx=30, pady=(18, 10))

        self.register_button = ctk.CTkButton(
            card,
            text="Utwórz konto administratora",
            width=320,
            height=38,
            command=self.on_register,
            fg_color="#16a34a",
            hover_color="#15803d",
        )
        self.register_button.grid(row=7, column=0, padx=30, pady=(6, 10))

        self.info_label = ctk.CTkLabel(
            card,
            text="Konta członków rodziny zakłada administrator w module „Użytkownicy”.",
            text_color=COLORS["subtle"],
            wraplength=320,
            font=ctk.CTkFont(size=12),
        )
        self.info_label.grid(row=8, column=0, padx=30, pady=(0, 20))

    def refresh(self):
        self.password_entry.delete(0, "end")
        self.status_label.configure(text="")
        if self.auth_service.has_users():
            self.register_button.grid_remove()
            self.info_label.grid()
        else:
            self.register_button.grid()
            self.info_label.grid_remove()
        self.login_entry.focus_set()

    def _handle_login(self):
        login = self.login_entry.get().strip()
        password = self.password_entry.get()

        if not login or not password:
            self.status_label.configure(text="Wprowadź login i hasło.")
            return

        try:
            user = self.auth_service.login(login, password)
        except AuthError as exc:
            self.status_label.configure(text=str(exc))
            return

        self.password_entry.delete(0, "end")
        self.on_success(user)
