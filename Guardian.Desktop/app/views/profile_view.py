import customtkinter as ctk

from app.services.auth_service import ApiAuthService, AuthError
from app.services.profile_service import MIN_PASSWORD_LENGTH, ProfileService
from app.views.components import (
    COLORS,
    PageView,
    PasswordEntry,
    build_back_footer,
    build_header,
    button,
    card,
    clear_label_image,
    font,
    icon_badge,
    run_in_background,
)
from app.views.theme import icon

FIELD_WIDTH = 340


class ProfileView(PageView):
    """Profil zalogowanego użytkownika: imię i nazwisko, e-mail (login) i hasło — jak w aplikacji mobilnej."""

    def __init__(self, parent, on_back, profile_service: ProfileService, auth_service: ApiAuthService, on_session_lost):
        super().__init__(parent)
        self.profile = profile_service
        self.auth = auth_service
        self.on_session_lost = on_session_lost  # np. nieudane ponowne logowanie po zmianie hasła
        self._busy = False

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        header = build_header(self, "Mój profil", " ", icon_name="person")
        self.subtitle = header.subtitle_label

        body = ctk.CTkScrollableFrame(self, fg_color="transparent")
        body.grid(row=1, column=0, sticky="nsew", padx=16, pady=4)
        body.grid_columnconfigure((0, 1, 2), weight=1, uniform="profile")

        # --- dane osobowe ---
        names = self._card(body, 0, "badge", "Imię i nazwisko", "Widoczne dla domowników, m.in. przy ocenie zdarzeń.")
        self.first_name = self._entry(names, "Imię")
        self.last_name = self._entry(names, "Nazwisko")
        self.name_button = self._submit(names, "Zapisz", "save", self._save_name)
        self.name_status = self._status(names)

        # --- e-mail ---
        email = self._card(body, 1, "mail", "E-mail (login)", "Nowym adresem logujesz się w aplikacji desktopowej i mobilnej.")
        self.current_email = ctk.CTkLabel(email, text="", text_color=COLORS["muted"], anchor="w")
        self.current_email.pack(anchor="w", padx=18, pady=(0, 6))
        self.new_email = self._entry(email, "Nowy adres e-mail")
        self.email_password = self._entry(email, "Obecne hasło (potwierdzenie)", secret=True)
        self.email_button = self._submit(email, "Zmień e-mail", "mail", self._change_email)
        self.email_status = self._status(email)

        # --- hasło ---
        password = self._card(body, 2, "lock", "Hasło",
                              f"Co najmniej {MIN_PASSWORD_LENGTH} znaków. Zmiana wyloguje Cię na innych urządzeniach (np. w telefonie).")
        self.current_password = self._entry(password, "Obecne hasło", secret=True)
        self.new_password = self._entry(password, f"Nowe hasło (min. {MIN_PASSWORD_LENGTH} znaków)", secret=True)
        self.repeat_password = self._entry(password, "Powtórz nowe hasło", secret=True)
        self.repeat_password.bind("<Return>", lambda _e: self._change_password())
        self.password_button = self._submit(password, "Zmień hasło", "lock", self._change_password)
        self.password_status = self._status(password)

        build_back_footer(self, on_back, row=2)

    # --- budowa ------------------------------------------------------------------------

    @staticmethod
    def _card(parent, column: int, icon_name: str, title: str, subtitle: str) -> ctk.CTkFrame:
        frame = card(parent)
        frame.grid(row=0, column=column, sticky="nsew", padx=6, pady=6)
        top = ctk.CTkFrame(frame, fg_color="transparent")
        top.pack(fill="x", padx=18, pady=(16, 6))
        icon_badge(top, icon_name, 40).pack(side="left")
        ctk.CTkLabel(top, text=title, font=font(17, bold=True)).pack(side="left", padx=12)
        ctk.CTkLabel(frame, text=subtitle, text_color=COLORS["subtle"], wraplength=FIELD_WIDTH, justify="left",
                     font=font(12)).pack(anchor="w", padx=18, pady=(0, 10))
        return frame

    @staticmethod
    def _entry(parent, placeholder: str, secret: bool = False) -> ctk.CTkEntry:
        entry_class = PasswordEntry if secret else ctk.CTkEntry
        entry = entry_class(parent, width=FIELD_WIDTH, height=40, placeholder_text=placeholder)
        entry.pack(anchor="w", padx=18, pady=4)
        return entry

    @staticmethod
    def _submit(parent, text: str, icon_name: str, command) -> ctk.CTkButton:
        widget = button(parent, text, command, "primary", icon_name, width=FIELD_WIDTH)
        widget.pack(anchor="w", padx=18, pady=(10, 4))
        return widget

    @staticmethod
    def _status(parent) -> ctk.CTkLabel:
        label = ctk.CTkLabel(parent, text="", wraplength=FIELD_WIDTH, justify="left", compound="left", anchor="w")
        label.pack(anchor="w", padx=18, pady=(2, 16))
        return label

    # --- odświeżanie -------------------------------------------------------------------

    def refresh(self):
        user = self.auth.current_user
        if user is None:
            return
        self.subtitle.configure(text=f"{user.full_name} · {user.email} · {user.role.label}")
        self.current_email.configure(text=f"Obecny: {user.email}")
        for entry, value in ((self.first_name, user.first_name), (self.last_name, user.last_name)):
            entry.delete(0, "end")
            entry.insert(0, value)
        for entry in (self.new_email, self.email_password, self.current_password, self.new_password, self.repeat_password):
            entry.delete(0, "end")
        for entry in (self.email_password, self.current_password, self.new_password, self.repeat_password):
            entry.hide_password()
        for label in (self.name_status, self.email_status, self.password_status):
            clear_label_image(label)

    # --- akcje ---------------------------------------------------------------------------

    def _run(self, task, status: ctk.CTkLabel, done_text, on_success=None):
        if self._busy:
            return
        self._busy = True
        for widget in (self.name_button, self.email_button, self.password_button):
            widget.configure(state="disabled")
        self._show(status, "Zapisywanie…", "muted")

        def done(result, error):
            self._busy = False
            for widget in (self.name_button, self.email_button, self.password_button):
                widget.configure(state="normal")
            if isinstance(error, AuthError):
                self._show(status, str(error), "error")
                if self.auth.current_user is None:
                    self.on_session_lost(str(error))
                return
            if error is not None:
                self._show(status, f"Nieoczekiwany błąd: {error}", "error")
                return
            self.refresh()
            if on_success:
                on_success()
            self._show(status, done_text, "ok")

        run_in_background(self, task, done)

    @staticmethod
    def _show(label: ctk.CTkLabel, text: str, kind: str):
        color, name = {"ok": (COLORS["ok_text"], "check_circle"), "error": (COLORS["danger_text"], "error"),
                       "muted": (COLORS["subtle"], "schedule")}[kind]
        label.configure(text=f"  {text}", text_color=color, image=icon(name, 16, color))

    def _save_name(self):
        first, last = self.first_name.get(), self.last_name.get()
        self._run(lambda: self.profile.update_name(first, last), self.name_status, "Zapisano imię i nazwisko.")

    def _change_email(self):
        email, password = self.new_email.get(), self.email_password.get()
        self._run(lambda: self.profile.change_email(email, password), self.email_status,
                  "E-mail zmieniony — od teraz logujesz się nowym adresem.")

    def _change_password(self):
        current, new, repeat = self.current_password.get(), self.new_password.get(), self.repeat_password.get()
        self._run(lambda: self.profile.change_password(current, new, repeat), self.password_status,
                  "Hasło zmienione. Inne urządzenia (np. telefon) wymagają ponownego logowania.")
