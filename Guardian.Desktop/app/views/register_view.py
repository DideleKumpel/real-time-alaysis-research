import customtkinter as ctk

from app.services.auth_service import AuthError, AuthService
from app.views.components import COLORS, PageView


class RegisterView(PageView):
    """Pierwsze uruchomienie: założenie konta administratora (właściciela systemu)."""

    FIELDS = [
        ("login", "Login", False),
        ("email", "Email", False),
        ("first_name", "Imię", False),
        ("last_name", "Nazwisko", False),
        ("password", "Hasło", True),
        ("password_repeat", "Powtórz hasło", True),
    ]

    def __init__(self, parent, auth_service: AuthService, on_back, on_success):
        super().__init__(parent)
        self.auth_service = auth_service
        self.on_back = on_back
        self.on_success = on_success

        self.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            self, text="Konto administratora", font=ctk.CTkFont(size=28, weight="bold"), text_color=COLORS["text"]
        ).grid(row=0, column=0, pady=(30, 4))
        ctk.CTkLabel(
            self,
            text="Pierwsze uruchomienie — utwórz konto właściciela systemu. Pozostałych domowników dodasz później.",
            text_color=COLORS["muted"],
        ).grid(row=1, column=0, pady=(0, 10))

        panel = ctk.CTkFrame(self, corner_radius=18, fg_color=COLORS["panel"])
        panel.grid(row=2, column=0, padx=20, pady=10)
        panel.grid_columnconfigure(0, weight=1)

        self.entries: dict[str, ctk.CTkEntry] = {}
        for index, (key, label, secret) in enumerate(self.FIELDS):
            ctk.CTkLabel(panel, text=label, text_color=COLORS["muted"]).grid(
                row=index * 2, column=0, sticky="w", padx=30, pady=(10 if index else 20, 2)
            )
            entry = ctk.CTkEntry(panel, width=420, placeholder_text=label, show="*" if secret else "")
            entry.grid(row=index * 2 + 1, column=0, padx=30, pady=(0, 4))
            self.entries[key] = entry
        self.entries["password_repeat"].bind("<Return>", lambda event: self._handle_submit())

        next_row = len(self.FIELDS) * 2
        self.status_label = ctk.CTkLabel(panel, text="", text_color=COLORS["danger_text"], wraplength=420)
        self.status_label.grid(row=next_row, column=0, padx=30, pady=(8, 0), sticky="w")

        ctk.CTkButton(
            panel,
            text="Utwórz konto",
            width=420,
            height=40,
            command=self._handle_submit,
            fg_color="#16a34a",
            hover_color="#15803d",
        ).grid(row=next_row + 1, column=0, padx=30, pady=(10, 8))

        ctk.CTkButton(
            panel,
            text="Wróć do logowania",
            width=420,
            height=36,
            command=self.on_back,
            fg_color=COLORS["neutral_hover"],
            hover_color=COLORS["neutral"],
        ).grid(row=next_row + 2, column=0, padx=30, pady=(0, 20))

    def refresh(self):
        self.status_label.configure(text="")
        self.entries["login"].focus_set()

    def _handle_submit(self):
        values = {key: entry.get() for key, entry in self.entries.items()}
        if values["password"] != values["password_repeat"]:
            self.status_label.configure(text="Hasła nie są takie same.")
            return

        try:
            user = self.auth_service.register_owner(
                values["login"], values["email"], values["first_name"], values["last_name"], values["password"]
            )
        except AuthError as exc:
            self.status_label.configure(text=str(exc))
            return

        for entry in self.entries.values():
            entry.delete(0, "end")
        self.on_success(user)
