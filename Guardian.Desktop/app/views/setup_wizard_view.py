"""Kreator pierwszego uruchomienia — uruchamia się, gdy stacja nie jest sparowana z Guardian.API."""

from __future__ import annotations

import socket

import customtkinter as ctk

from app.api.dto import FamilyRef, MeDto
from app.models.user import Member
from app.services.auth_service import AuthError
from app.services.setup_service import ImportChoice, ImportKind, ImportResult, SetupService
from app.views.components import COLORS, PageView, run_in_background

STEPS = ["Serwer", "Konto", "Rodzina", "Stacja", "Import danych", "Gotowe"]
FIELD_WIDTH = 420
CHOICE_FAMILY = "Osoba bez konta"
CHOICE_SKIP = "Pomiń (zostaje tylko na tym komputerze)"


class SetupWizardView(PageView):
    def __init__(self, parent, setup: SetupService, default_url: str, on_finished):
        super().__init__(parent)
        self.setup = setup
        self.default_url = default_url
        self.on_finished = on_finished

        self.base_url = default_url
        self.me: MeDto | None = None
        self.family: FamilyRef | None = None
        self.members: list[Member] = []
        self.import_result: ImportResult | None = None
        self.notice: str | None = None
        self._step = 0
        self._busy = False
        self._progress_message: str | None = None  # ustawiane przez wątek importu, wyświetlane przez wątek UI

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        header = ctk.CTkFrame(self, fg_color=COLORS["panel"], corner_radius=16)
        header.grid(row=0, column=0, sticky="ew", padx=20, pady=(20, 10))
        header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(header, text="Konfiguracja stacji Guardian", font=ctk.CTkFont(size=26, weight="bold"),
                     text_color=COLORS["text"]).grid(row=0, column=0, padx=20, pady=(18, 4), sticky="w")
        self.step_label = ctk.CTkLabel(header, text="", text_color=COLORS["muted"])
        self.step_label.grid(row=1, column=0, padx=20, pady=(0, 18), sticky="w")

        self.body = ctk.CTkScrollableFrame(self, fg_color=COLORS["panel"], corner_radius=16)
        self.body.grid(row=1, column=0, sticky="nsew", padx=20, pady=(0, 20))
        self.body.grid_columnconfigure(0, weight=1)

        self.status_label: ctk.CTkLabel | None = None

    # --- nawigacja -----------------------------------------------------------------------

    def start(self, notice: str | None = None) -> None:
        """Od początku (np. po odłączeniu stacji). Dane lokalne zostają."""
        self.notice = notice
        self.me, self.family, self.members, self.import_result = None, None, [], None
        self._step = 0

    def refresh(self):
        self._render()

    def _go(self, step: int) -> None:
        self._step = step
        self._render()

    def _render(self) -> None:
        for child in self.body.winfo_children():
            child.destroy()
        self.step_label.configure(
            text=f"Krok {self._step + 1}/{len(STEPS)}: {STEPS[self._step]}   ·   " + "  →  ".join(STEPS)
        )
        [self._server, self._account, self._family, self._station, self._import, self._done][self._step]()

    # --- elementy formularza -----------------------------------------------------------

    def _text(self, text: str, color: str = "muted", size: int = 14, bold: bool = False) -> ctk.CTkLabel:
        label = ctk.CTkLabel(self.body, text=text, text_color=COLORS[color], wraplength=760, justify="left",
                             font=ctk.CTkFont(size=size, weight="bold" if bold else "normal"))
        label.pack(anchor="w", padx=30, pady=(14, 2))
        return label

    def _entry(self, label: str, value: str = "", secret: bool = False) -> ctk.CTkEntry:
        self._text(label)
        entry = ctk.CTkEntry(self.body, width=FIELD_WIDTH, show="*" if secret else "")
        entry.insert(0, value)
        entry.pack(anchor="w", padx=30)
        return entry

    def _button(self, text: str, command, color: str = COLORS["primary"]) -> ctk.CTkButton:
        button = ctk.CTkButton(self.body, text=text, command=command, width=FIELD_WIDTH, height=40, fg_color=color,
                               hover_color=color)
        button.pack(anchor="w", padx=30, pady=(18, 4))
        return button

    def _status(self) -> None:
        self.status_label = ctk.CTkLabel(self.body, text="", text_color=COLORS["danger_text"], wraplength=760, justify="left")
        self.status_label.pack(anchor="w", padx=30, pady=(8, 20))

    def _set_status(self, text: str, error: bool = True) -> None:
        if self.status_label is not None and self.status_label.winfo_exists():
            self.status_label.configure(text=text, text_color=COLORS["danger_text"] if error else COLORS["ok_text"])

    def _run(self, task, on_success, busy_text: str = "Łączenie z serwerem…") -> None:
        """`task` działa w wątku w tle — nie może dotykać widgetów (wartości pól czytamy wcześniej)."""
        if self._busy:
            return
        self._busy = True
        self._progress_message = None
        self._set_status(busy_text, error=False)
        self.after(200, self._show_progress)

        def done(result, error):
            self._busy = False
            if isinstance(error, AuthError):
                self._set_status(str(error))
            elif error is not None:
                self._set_status(f"Nieoczekiwany błąd: {error}")
            else:
                on_success(result)

        run_in_background(self, task, done)

    # --- 1. serwer ------------------------------------------------------------------------

    def _server(self) -> None:
        if self.notice:
            self._text(self.notice, color="warn", bold=True)
        self._text("Podaj adres serwera Guardian.API. Stacja wysyła do niego zdarzenia i pobiera bazę twarzy rodziny.\n"
                   "Monitoring i nagrywanie działają także bez połączenia — dane czekają w kolejce.")
        url = self._entry("Adres serwera", self.base_url)

        def submit():
            value = url.get()
            self._run(lambda: self.setup.check_server(value), self._server_ok, "Sprawdzanie serwera…")

        self._button("Sprawdź połączenie i dalej", submit)
        self._status()

    def _server_ok(self, url: str) -> None:
        self.base_url = url
        self._go(1)

    # --- 2. konto -------------------------------------------------------------------------

    def _account(self) -> None:
        self._text("Zaloguj się kontem administratora rodziny albo załóż nowe konto.")
        mode = ctk.CTkSegmentedButton(self.body, values=["Mam konto", "Nowe konto"])
        mode.pack(anchor="w", padx=30, pady=(10, 0))
        email = self._entry("E-mail")
        password = self._entry("Hasło (min. 8 znaków)", secret=True)
        names = ctk.CTkFrame(self.body, fg_color="transparent")
        first = ctk.CTkEntry(names, width=205, placeholder_text="Imię")
        last = ctk.CTkEntry(names, width=205, placeholder_text="Nazwisko")
        first.pack(side="left", padx=(0, 10))
        last.pack(side="left")
        button = self._button("Zaloguj", lambda: None)
        self._status()

        def submit():
            values = (email.get(), password.get())
            if mode.get() == "Nowe konto":
                names_values = (first.get(), last.get())
                task = lambda: self.setup.register(self.base_url, *values, *names_values)
            else:
                task = lambda: self.setup.sign_in(self.base_url, *values)
            self._run(task, self._signed_in)

        def switch(value):
            if value == "Nowe konto":
                names.pack(anchor="w", padx=30, pady=(12, 0), before=button)
                button.configure(text="Załóż konto")
            else:
                names.pack_forget()
                button.configure(text="Zaloguj")

        button.configure(command=submit)
        password.bind("<Return>", lambda event: submit())
        mode.configure(command=switch)
        mode.set("Mam konto")
        ctk.CTkButton(self.body, text="Wstecz", command=lambda: self._go(0), width=120, fg_color=COLORS["neutral"],
                      hover_color=COLORS["neutral_hover"]).pack(anchor="w", padx=30)

    def _signed_in(self, me: MeDto) -> None:
        self.me = me
        self._go(2)

    # --- 3. rodzina ------------------------------------------------------------------------

    def _family(self) -> None:
        families = self.setup.admin_families(self.me)
        self._text(f"Zalogowano: {self.me.first_name} {self.me.last_name} ({self.me.email})", color="ok_text")
        choices = {f"{f.name} ({f.role.label})": f for f in families}
        if choices:
            self._text("Wybierz rodzinę, do której należy ten komputer (wymagana rola administratora):")
            menu = ctk.CTkOptionMenu(self.body, values=list(choices), width=FIELD_WIDTH)
            menu.pack(anchor="w", padx=30)
            self._button("Dalej", lambda: self._family_chosen(choices[menu.get()]))
            self._text("…albo utwórz nową rodzinę:", color="subtle")
        else:
            self._text("Nie jesteś administratorem żadnej rodziny — utwórz nową (zostaniesz jej właścicielem).")
        name = self._entry("Nazwa rodziny", "Dom" if not choices else "")

        def create():
            value = name.get()
            self._run(lambda: self.setup.create_family(value), self._family_chosen)

        self._button("Utwórz rodzinę i dalej", create, "#16a34a")
        self._status()

    def _family_chosen(self, family: FamilyRef) -> None:
        self.family = family
        self._go(3)

    # --- 4. stacja ------------------------------------------------------------------------

    def _station(self) -> None:
        self._text(f"Rodzina: {self.family.name}", color="ok_text")
        self._text("Nazwa stacji widoczna dla domowników (np. „Komputer salon”). Klucz stacji zostanie zapisany\n"
                   "w Menedżerze poświadczeń Windows i nie jest nigdzie wyświetlany.")
        name = self._entry("Nazwa stacji", socket.gethostname())

        def pair():
            value = name.get()
            self._run(lambda: self._pair_and_load(value), self._paired)

        self._button("Sparuj stację", pair)
        self._status()

    def _pair_and_load(self, name: str) -> list[Member]:
        self.setup.pair(self.family, name)
        return self.setup.family_members()

    def _paired(self, members: list[Member]) -> None:
        self.members = members
        self._go(4)

    # --- 5. import ------------------------------------------------------------------------

    def _import(self) -> None:
        persons = self.setup.persons_to_import()
        self._text("Stacja sparowana.", color="ok_text", bold=True)
        menus: dict[int, ctk.CTkOptionMenu] = {}
        member_choices = {f"Domownik z kontem: {m.full_name} ({m.email})": m for m in self.members}

        if persons:
            self._text("Znane twarze zapisane na tym komputerze — wskaż, kim jest każda osoba. Zdjęcia zostaną wysłane\n"
                       "do serwera razem z istniejącymi wektorami (bez ponownego liczenia).")
            for person in persons:
                row = ctk.CTkFrame(self.body, fg_color=COLORS["panel_alt"], corner_radius=10)
                row.pack(anchor="w", fill="x", padx=30, pady=3)
                ctk.CTkLabel(row, text=f"{person.name} · zdjęć: {person.sample_count}", width=260, anchor="w",
                             text_color=COLORS["text"]).pack(side="left", padx=12, pady=8)
                menu = ctk.CTkOptionMenu(row, values=[CHOICE_FAMILY, *member_choices, CHOICE_SKIP], width=440)
                match = next((label for label, m in member_choices.items() if m.first_name.lower() == person.name.lower()), None)
                menu.set(match or CHOICE_FAMILY)
                menu.pack(side="left", padx=8, pady=8)
                menus[person.id] = menu
        else:
            self._text("Brak lokalnych danych twarzy do przeniesienia.")

        history = ctk.CTkCheckBox(self.body, text="Wyślij do serwera także wcześniejsze zdarzenia z tego komputera")
        history.pack(anchor="w", padx=30, pady=(16, 0))
        self._text("Lokalne konta użytkowników nie są przenoszone (hasła nie trafiają do serwera) — domowników dodasz\n"
                   "na ekranie „Użytkownicy” albo zaprosisz kodem.", color="subtle", size=12)

        def submit():
            choices = {}
            for person_id, menu in menus.items():
                value = menu.get()
                if value == CHOICE_SKIP:
                    choices[person_id] = ImportChoice(ImportKind.SKIP)
                elif value == CHOICE_FAMILY:
                    choices[person_id] = ImportChoice(ImportKind.FAMILY)
                else:
                    choices[person_id] = ImportChoice(ImportKind.MEMBER, member_choices[value])
            send_history = bool(history.get())
            self._run(lambda: self.setup.import_local_data(choices, send_history, self._progress),
                      self._imported, "Import danych…")

        self._button("Importuj i dalej", submit, "#16a34a")
        self._status()

    def _progress(self, message: str) -> None:
        """Wołane z wątku importu — tylko zapis; etykietę aktualizuje `_show_progress` w wątku UI."""
        self._progress_message = message

    def _show_progress(self) -> None:
        if not self._busy:
            return
        if self._progress_message:
            self._set_status(self._progress_message, error=False)
        self.after(200, self._show_progress)

    def _imported(self, result: ImportResult) -> None:
        self.import_result = result
        self._go(5)

    # --- 6. gotowe ------------------------------------------------------------------------

    def _done(self) -> None:
        result = self.import_result
        self._text("Konfiguracja zakończona", color="ok_text", size=20, bold=True)
        if result is not None:
            self._text(f"Przeniesione profile twarzy: {result.persons} · wysłane zdjęcia: {result.samples}"
                       f" · zdarzenia z historii w kolejce: {result.incidents}")
        self._text("Stacja wyśle listę kamer i ustawienia AI, a następnie będzie w tle wysyłać zdarzenia\n"
                   "i pobierać zmiany w bazie twarzy rodziny (np. zdjęcia dodane w aplikacji mobilnej).")
        self._button("Rozpocznij", lambda: self._run(self.setup.finish, self.on_finished,
                                                     "Uruchamianie synchronizacji…"), "#16a34a")
        self._status()
