from tkinter import messagebox

import customtkinter as ctk

from app.models.user import Invitation, Member, UserRole
from app.services.auth_service import ApiAuthService, AuthError
from app.services.user_service import ApiUserService
from app.views.components import COLORS, PageView, PasswordEntry, action_button, build_back_footer, build_header, run_in_background, button, card

# Rolę Owner nadaje/odbiera właściciel — w formularzu tylko role zarządzane przez administratora.
ROLE_CHOICES = {UserRole.MEMBER.label: UserRole.MEMBER, UserRole.ADMIN.label: UserRole.ADMIN}
COLUMNS = ["Imię i nazwisko", "E-mail", "Rola", "Profil twarzy", ""]


class UserManagementView(PageView):
    """Członkowie rodziny tej stacji (dane z Guardian.API). Administrator zakłada konta, zmienia role i zaprasza."""

    FORM_FIELDS = [
        ("email", "E-mail", False),
        ("first_name", "Imię", False),
        ("last_name", "Nazwisko", False),
        ("password", "Hasło (min. 8 znaków)", True),
    ]

    def __init__(self, parent, on_back, user_service: ApiUserService, auth_service: ApiAuthService):
        super().__init__(parent)
        self.user_service = user_service
        self.auth_service = auth_service
        self._loading = False

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(3, weight=1)

        build_header(self, "Użytkownicy", "Członkowie rodziny dostają alerty o incydentach w aplikacji mobilnej.", icon_name="group")

        self.form = card(self, corner_radius=16)
        self.form.grid(row=1, column=0, sticky="ew", padx=20, pady=6)
        self.entries: dict[str, ctk.CTkEntry] = {}
        for column, (key, label, secret) in enumerate(self.FORM_FIELDS):
            self.form.grid_columnconfigure(column, weight=1)
            ctk.CTkLabel(self.form, text=label, text_color=COLORS["muted"]).grid(row=0, column=column, padx=8, pady=(14, 2), sticky="w")
            entry = (PasswordEntry if secret else ctk.CTkEntry)(self.form, placeholder_text=label.split(" (")[0])
            entry.grid(row=1, column=column, padx=8, pady=(0, 6), sticky="ew")
            self.entries[key] = entry

        ctk.CTkLabel(self.form, text="Rola", text_color=COLORS["muted"]).grid(row=0, column=4, padx=8, pady=(14, 2), sticky="w")
        self.role_menu = ctk.CTkOptionMenu(self.form, values=list(ROLE_CHOICES), width=170)
        self.role_menu.set(UserRole.MEMBER.label)
        self.role_menu.grid(row=1, column=4, padx=8, pady=(0, 6))
        action_button(self.form, "Załóż konto", self._add_member, "#16a34a", width=120).grid(row=1, column=5, padx=(8, 14), pady=(0, 6))

        invite = ctk.CTkFrame(self.form, fg_color="transparent")
        invite.grid(row=2, column=0, columnspan=6, sticky="ew", padx=8, pady=(4, 14))
        ctk.CTkLabel(invite, text="Domownik ma już konto? Wygeneruj kod zaproszenia (ważny 7 dni):",
                     text_color=COLORS["subtle"]).pack(side="left", padx=(0, 8))
        self.invite_role = ctk.CTkOptionMenu(invite, values=list(ROLE_CHOICES), width=170)
        self.invite_role.set(UserRole.MEMBER.label)
        self.invite_role.pack(side="left", padx=4)
        action_button(invite, "Nowy kod", self._create_invitation, COLORS["primary"]).pack(side="left", padx=4)
        self.invitations_label = ctk.CTkLabel(invite, text="", text_color=COLORS["muted"])
        self.invitations_label.pack(side="left", padx=12)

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

    # --- ładowanie danych w tle -------------------------------------------------------------

    def refresh(self):
        if self._is_admin():
            self.form.grid()
        else:
            self.form.grid_remove()
        self._load()

    def _load(self):
        if self._loading:
            return
        self._loading = True
        self._set_status("Wczytywanie z serwera…")

        def task():
            members = self.user_service.list_members()
            invitations = self.user_service.list_invitations() if self._is_admin() else []
            return members, invitations

        def done(result, error):
            self._loading = False
            if not self.visible:
                return
            if error is not None:
                self._render_members([])
                self._set_status(f"{error} — lista domowników wymaga połączenia z serwerem.", error=True)
                return
            members, invitations = result
            self._render_members(members)
            self._render_invitations(invitations)
            self._set_status("" if self._is_admin() else "Podgląd — zmiany może wprowadzać tylko administrator.")

        run_in_background(self, task, done)

    def _render_members(self, members: list[Member]):
        for child in self.table.winfo_children():
            child.destroy()
        for column, label in enumerate(COLUMNS):
            ctk.CTkLabel(self.table, text=label, font=ctk.CTkFont(size=14, weight="bold"), text_color=COLORS["subtle"]).grid(
                row=0, column=column, padx=10, pady=(14, 8), sticky="w"
            )

        current = self.auth_service.current_user
        for row, member in enumerate(members, start=1):
            you = " (Ty)" if current is not None and member.user_id == current.id else ""
            email = member.email if member.email_confirmed else f"{member.email}  · ✉ czeka na aktywację"
            values = [member.full_name + you, email, member.role.label, "tak" if member.has_face_profile else "—"]
            for column, value in enumerate(values):
                ctk.CTkLabel(self.table, text=value, text_color=COLORS["muted"]).grid(row=row, column=column, padx=10, pady=8, sticky="w")
            if self._is_admin() and you == "":
                self._build_actions(row, member)

    def _render_invitations(self, invitations: list[Invitation]):
        if not invitations:
            self.invitations_label.configure(text="Brak aktywnych kodów.")
            return
        codes = ", ".join(f"{i.code} ({i.role.label}, do {i.expires_at:%d.%m})" for i in invitations[:3])
        more = f" i {len(invitations) - 3} więcej" if len(invitations) > 3 else ""
        self.invitations_label.configure(text=f"Aktywne kody: {codes}{more}")

    def _build_actions(self, row: int, member: Member):
        actions = ctk.CTkFrame(self.table, fg_color="transparent")
        actions.grid(row=row, column=len(COLUMNS) - 1, padx=6, pady=4, sticky="e")
        if member.role is not UserRole.OWNER:
            other = UserRole.MEMBER if member.role is UserRole.ADMIN else UserRole.ADMIN
            action_button(actions, f"→ {other.label}", lambda: self._apply(
                lambda: self.user_service.set_role(member.user_id, other), f"Zmieniono rolę: {member.full_name}"),
                COLORS["primary"], width=150).pack(side="left", padx=3)
        action_button(actions, "Usuń z rodziny", lambda: self._remove(member), COLORS["danger"], width=120).pack(side="left", padx=3)

    # --- akcje --------------------------------------------------------------------------

    def _apply(self, operation, success_message, on_success=None):
        """`operation` działa w tle (wywołanie API); `on_success` w wątku UI.
        `success_message` — tekst albo funkcja wyniku operacji zwracająca tekst."""
        self._set_status("Zapisywanie…")

        def done(result, error):
            if isinstance(error, AuthError):
                self._set_status(str(error), error=True)
            elif error is not None:
                self._set_status(f"Nieoczekiwany błąd: {error}", error=True)
            else:
                if on_success is not None:
                    on_success()
                self._set_status(success_message(result) if callable(success_message) else success_message)
                self._load()

        run_in_background(self, operation, done)

    def _add_member(self):
        values = {key: entry.get() for key, entry in self.entries.items()}
        role = ROLE_CHOICES[self.role_menu.get()]

        def clear_form():
            for entry in self.entries.values():
                entry.delete(0, "end")

        def created(member):
            message = f"Założono konto {member.email} ({role.label})."
            if not member.email_confirmed:
                message += " Domownik dostał e-mail z linkiem aktywacyjnym — zaloguje się po jego kliknięciu."
            return message

        self._apply(lambda: self.user_service.add_member(**values, role=role), created, clear_form)

    def _create_invitation(self):
        role = ROLE_CHOICES[self.invite_role.get()]

        def done(invitation, error):
            if error is not None:
                self._set_status(str(error), error=True)
                return
            self.clipboard_clear()
            self.clipboard_append(invitation.code)
            self._set_status(f"Kod zaproszenia: {invitation.code} (skopiowano do schowka) — "
                             f"domownik wpisuje go w aplikacji mobilnej.")
            self._load()

        run_in_background(self, lambda: self.user_service.create_invitation(role), done)

    def _remove(self, member: Member):
        if not messagebox.askyesno("Usuń z rodziny", f"Usunąć {member.full_name} z rodziny?\n"
                                   "Konto zostaje, ale traci dostęp do tej rodziny i jej alertów.", parent=self):
            return
        self._apply(lambda: self.user_service.remove_member(member.user_id), f"Usunięto z rodziny: {member.full_name}")
