from tkinter import messagebox

import customtkinter as ctk

from app.models.user import User, UserRole
from app.services.auth_service import AuthError, AuthService
from app.services.user_service import UserService
from app.views.components import COLORS, PageView, action_button, build_back_footer, build_header

ROLE_CHOICES = {role.label: role for role in UserRole}
COLUMNS = ["Login", "Imię i nazwisko", "Email", "Rola", "Status", ""]


class UserManagementView(PageView):
    """Członkowie rodziny. Administrator dodaje konta, zmienia role i blokuje dostęp."""

    FORM_FIELDS = [
        ("login", "Login", False),
        ("email", "Email", False),
        ("first_name", "Imię", False),
        ("last_name", "Nazwisko", False),
        ("password", "Hasło", True),
    ]

    def __init__(self, parent, on_back, user_service: UserService, auth_service: AuthService):
        super().__init__(parent)
        self.user_service = user_service
        self.auth_service = auth_service

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(3, weight=1)

        build_header(self, "Użytkownicy", "Członkowie rodziny otrzymują alerty o incydentach (w kolejnym etapie — na telefon).")

        self.form = ctk.CTkFrame(self, fg_color=COLORS["panel"], corner_radius=16)
        self.form.grid(row=1, column=0, sticky="ew", padx=20, pady=6)
        self.entries: dict[str, ctk.CTkEntry] = {}
        for column, (key, label, secret) in enumerate(self.FORM_FIELDS):
            self.form.grid_columnconfigure(column, weight=1)
            ctk.CTkLabel(self.form, text=label, text_color=COLORS["muted"]).grid(row=0, column=column, padx=8, pady=(14, 2), sticky="w")
            entry = ctk.CTkEntry(self.form, placeholder_text=label, show="*" if secret else "")
            entry.grid(row=1, column=column, padx=8, pady=(0, 14), sticky="ew")
            self.entries[key] = entry

        ctk.CTkLabel(self.form, text="Rola", text_color=COLORS["muted"]).grid(row=0, column=5, padx=8, pady=(14, 2), sticky="w")
        self.role_menu = ctk.CTkOptionMenu(self.form, values=list(ROLE_CHOICES), width=170)
        self.role_menu.set(UserRole.MEMBER.label)
        self.role_menu.grid(row=1, column=5, padx=8, pady=(0, 14))
        action_button(self.form, "Dodaj", self._add_user, "#16a34a", width=100).grid(row=1, column=6, padx=(8, 14), pady=(0, 14))

        self.status_label = ctk.CTkLabel(self, text="", text_color=COLORS["ok_text"])
        self.status_label.grid(row=2, column=0, sticky="w", padx=24, pady=(2, 0))

        self.table = ctk.CTkScrollableFrame(self, fg_color=COLORS["panel"], corner_radius=16)
        self.table.grid(row=3, column=0, padx=20, pady=8, sticky="nsew")
        for column in range(len(COLUMNS)):
            self.table.grid_columnconfigure(column, weight=1 if column < len(COLUMNS) - 1 else 0)

        build_back_footer(self, on_back, row=4)

    def _is_admin(self) -> bool:
        user = self.auth_service.current_user
        return user is not None and user.is_admin

    def _set_status(self, text: str, error: bool = False):
        self.status_label.configure(text=text, text_color=COLORS["danger_text"] if error else COLORS["ok_text"])

    def refresh(self):
        if self._is_admin():
            self.form.grid()
        else:
            self.form.grid_remove()
            self._set_status("Podgląd — zmiany może wprowadzać tylko administrator.")

        for child in self.table.winfo_children():
            child.destroy()

        for column, label in enumerate(COLUMNS):
            ctk.CTkLabel(self.table, text=label, font=ctk.CTkFont(size=14, weight="bold"), text_color="#e2e8f0").grid(
                row=0, column=column, padx=10, pady=(14, 8), sticky="w"
            )

        current = self.auth_service.current_user
        for row, user in enumerate(self.user_service.list_users(), start=1):
            you = " (Ty)" if current is not None and user.id == current.id else ""
            values = [
                user.login + you,
                user.full_name,
                user.email,
                user.role.label,
                "Aktywny" if user.is_active else "Zablokowany",
            ]
            for column, value in enumerate(values):
                color = COLORS["muted"] if user.is_active else COLORS["subtle"]
                if column == 4:
                    color = COLORS["ok"] if user.is_active else COLORS["danger_text"]
                ctk.CTkLabel(self.table, text=value, text_color=color).grid(row=row, column=column, padx=10, pady=8, sticky="w")

            if self._is_admin():
                self._build_actions(row, user)

    def _build_actions(self, row: int, user: User):
        actions = ctk.CTkFrame(self.table, fg_color="transparent")
        actions.grid(row=row, column=len(COLUMNS) - 1, padx=6, pady=4, sticky="e")
        other_role = UserRole.MEMBER if user.is_admin else UserRole.ADMIN
        action_button(actions, f"→ {other_role.label}", lambda: self._apply(lambda: self.user_service.set_role(user.id, other_role)),
                      COLORS["primary"], width=150).pack(side="left", padx=3)
        action_button(actions, "Zablokuj" if user.is_active else "Odblokuj",
                      lambda: self._apply(lambda: self.user_service.set_active(user.id, not user.is_active)),
                      COLORS["neutral"], width=95).pack(side="left", padx=3)
        action_button(actions, "Usuń", lambda: self._delete(user), COLORS["danger"], width=70).pack(side="left", padx=3)

    def _apply(self, operation):
        try:
            user = operation()
        except AuthError as exc:
            self._set_status(str(exc), error=True)
            return
        self._set_status(f"Zapisano zmiany: {user.login}")
        self.refresh()

    def _add_user(self):
        values = {key: entry.get() for key, entry in self.entries.items()}
        try:
            user = self.user_service.add_member(**values, role=ROLE_CHOICES[self.role_menu.get()])
        except AuthError as exc:
            self._set_status(str(exc), error=True)
            return
        for entry in self.entries.values():
            entry.delete(0, "end")
        self._set_status(f"Dodano użytkownika {user.login} ({user.role.label}).")
        self.refresh()

    def _delete(self, user: User):
        if not messagebox.askyesno("Usuń użytkownika", f"Usunąć konto „{user.login}”?", parent=self):
            return
        try:
            self.user_service.delete_user(user.id)
        except AuthError as exc:
            self._set_status(str(exc), error=True)
            return
        self._set_status(f"Usunięto użytkownika {user.login}.")
        self.refresh()
