import customtkinter as ctk

from app.config import settings as config
from app.config.sensitivity import SENSITIVITY_PROFILES, get_profile
from app.models.app_settings import AiSettings
from app.services.auth_service import ApiAuthService as AuthService
from app.services.idle_logout_service import IDLE_MINUTES_CHOICES, IdleLogoutService
from app.services.monitoring_service import MonitoringService, MonitoringState
from app.services.settings_service import SettingsService
from app.views.components import COLORS, PageView, build_back_footer, build_header, run_in_background, button, card


def _section(parent, row: int, title: str, subtitle: str) -> ctk.CTkFrame:
    frame = card(parent, corner_radius=16)
    frame.grid(row=row, column=0, sticky="ew", padx=4, pady=6)
    frame.grid_columnconfigure(0, weight=1)
    ctk.CTkLabel(frame, text=title, font=ctk.CTkFont(size=17, weight="bold"), text_color=COLORS["text"]).grid(
        row=0, column=0, padx=18, pady=(14, 0), sticky="w"
    )
    ctk.CTkLabel(frame, text=subtitle, text_color=COLORS["subtle"], wraplength=1100, justify="left").grid(
        row=1, column=0, padx=18, pady=(0, 8), sticky="w"
    )
    return frame


class SettingsView(PageView):
    """Ustawienia: czułość 1-5, model rozpoznawania twarzy, model YOLO, augmentacja zdjęć i automatyczne wylogowanie."""

    tick_interval_ms = 500

    def __init__(self, parent, on_back, settings_service: SettingsService, monitoring: MonitoringService, auth_service: AuthService,
                 idle_logout: IdleLogoutService):
        super().__init__(parent)
        self.idle_logout = idle_logout
        self.settings_service = settings_service
        self.monitoring = monitoring
        self.auth_service = auth_service
        self._applying = False

        self.face_choices = {f"{name} — {description}": name for name, (_, description) in config.FACE_MODELS.items()}
        self.yolo_choices = {option.label: option.id for option in settings_service.yolo_models}

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        build_header(self, "Ustawienia", "AI (zmiana modelu zatrzymuje na chwilę monitoring i przelicza bazę znanych twarzy) oraz automatyczne wylogowanie.", icon_name="tune")

        body = ctk.CTkScrollableFrame(self, fg_color="transparent")
        body.grid(row=1, column=0, sticky="nsew", padx=16, pady=4)
        body.grid_columnconfigure(0, weight=1)

        sensitivity = _section(body, 0, "Czułość systemu",
                               "1 = najmniej fałszywych alarmów, 5 = najbardziej czujny. Wpływa na próg rozpoznania twarzy, "
                               "detekcję ruchu i osób oraz na to, ile podejrzanych klatek potrzeba do alarmu.")
        self.sensitivity = ctk.CTkSegmentedButton(sensitivity, values=[str(level) for level in SENSITIVITY_PROFILES],
                                                  command=lambda _: self._update_preview(), width=400)
        self.sensitivity.grid(row=2, column=0, padx=18, pady=4, sticky="w")
        self.sensitivity_label = ctk.CTkLabel(sensitivity, text="", font=ctk.CTkFont(size=14, weight="bold"), text_color=COLORS["text"])
        self.sensitivity_label.grid(row=3, column=0, padx=18, pady=(6, 0), sticky="w")
        self.sensitivity_details = ctk.CTkLabel(sensitivity, text="", text_color=COLORS["muted"], justify="left", wraplength=1100)
        self.sensitivity_details.grid(row=4, column=0, padx=18, pady=(0, 14), sticky="w")

        face = _section(body, 1, "Model rozpoznawania twarzy (DeepFace)",
                        "Embeddingi różnych modeli są nieporównywalne — po zmianie baza twarzy jest przeliczana ze zapisanych zdjęć. "
                        "Przy pierwszym użyciu model może zostać pobrany z internetu.")
        self.face_menu = ctk.CTkOptionMenu(face, values=list(self.face_choices), width=520, command=lambda _: self._update_preview())
        self.face_menu.grid(row=2, column=0, padx=18, pady=(4, 14), sticky="w")

        yolo = _section(body, 2, "Model detekcji osób i głów (YOLO)",
                        "Modele z części badawczej (models/YOLO). Metryki pochodzą z tabeli porównawczej — modele 'm' są dokładniejsze, 's'/'n' szybsze.")
        self.yolo_menu = ctk.CTkOptionMenu(yolo, values=list(self.yolo_choices) or ["—"], width=520)
        self.yolo_menu.grid(row=2, column=0, padx=18, pady=(4, 14), sticky="w")

        augmentation = _section(body, 3, "Augmentacja zdjęć twarzy",
                                "Do każdego zdjęcia domownika dodawane są warianty symulujące słabszą kamerę: rozmycie, niska rozdzielczość, "
                                "kompresja, przyciemnienie, szum. Najwięcej daje wariant niskiej rozdzielczości (kamery o małej "
                                "rozdzielczości / osoba daleko). Z Facenet512 nie zwiększał pomyłek w testach; z Facenet "
                                "część obcych twarzy zaczynała być uznawana za domownika.")
        self.augmentation = ctk.CTkSwitch(augmentation, text="Porównuj także z wariantami o obniżonej jakości", command=self._update_preview)
        self.augmentation.grid(row=2, column=0, padx=18, pady=(4, 14), sticky="w")

        session = _section(body, 4, "Automatyczne wylogowanie",
                           "Po tym czasie bez ruchu myszą i bez użycia klawiatury użytkownik jest wylogowywany (30 s wcześniej "
                           "pojawia się ostrzeżenie). Kamery, analiza AI i nagrywanie działają dalej. Zmiana zapisuje się od razu.")
        self.idle_minutes = ctk.CTkSegmentedButton(session, values=[f"{m} min" for m in IDLE_MINUTES_CHOICES],
                                                   command=self._save_idle_minutes)
        self.idle_minutes.grid(row=2, column=0, padx=18, pady=(4, 14), sticky="w")

        actions = card(self, corner_radius=12)
        actions.grid(row=2, column=0, sticky="ew", padx=20, pady=(6, 0))
        actions.grid_columnconfigure(1, weight=1)
        self.save_button = button(actions, "Zapisz i zastosuj", self._save, "primary", "save", width=200)
        self.save_button.grid(row=0, column=0, padx=16, pady=12)
        self.status_label = ctk.CTkLabel(actions, text="", text_color=COLORS["ok_text"], wraplength=900, justify="left")
        self.status_label.grid(row=0, column=1, padx=8, sticky="w")

        build_back_footer(self, on_back, row=3)

    def _is_admin(self) -> bool:
        user = self.auth_service.current_user
        return user is not None and user.is_admin

    def _selected(self) -> AiSettings:
        return AiSettings(
            sensitivity=int(self.sensitivity.get()),
            face_model=self.face_choices[self.face_menu.get()],
            yolo_model=self.yolo_choices.get(self.yolo_menu.get(), self.settings_service.current.yolo_model),
            augmentation=bool(self.augmentation.get()),
        )

    def refresh(self):
        current = self.settings_service.current
        self.sensitivity.set(str(current.sensitivity))
        self.face_menu.set(next(label for label, name in self.face_choices.items() if name == current.face_model))
        option = self.settings_service.find_yolo_model(current.yolo_model)
        if option is not None:
            self.yolo_menu.set(option.label)
        if current.augmentation:
            self.augmentation.select()
        else:
            self.augmentation.deselect()

        self.idle_minutes.set(f"{self.idle_logout.minutes} min")
        editable = self._is_admin()
        for widget in (self.idle_minutes, self.sensitivity, self.face_menu, self.yolo_menu, self.augmentation, self.save_button):
            widget.configure(state="normal" if editable else "disabled")
        if not editable:
            self.status_label.configure(text="Podgląd — ustawienia może zmieniać tylko administrator.", text_color=COLORS["subtle"])
        elif not self._applying:
            self.status_label.configure(text="")
        self._update_preview()

    def _save_idle_minutes(self, value: str):
        if not self._is_admin():
            self.idle_minutes.set(f"{self.idle_logout.minutes} min")
            return
        minutes = int(value.split()[0])
        self.idle_logout.set_minutes(minutes)
        self.status_label.configure(text=f"Automatyczne wylogowanie: po {minutes} min bezczynności.", text_color=COLORS["ok_text"])

    def _update_preview(self):
        selected = self._selected()
        profile = get_profile(selected.sensitivity)
        override = (
            "każda obca twarz alarmuje" if profile.known_override_ratio is None
            else f"ignoruj, gdy klatek „domownik” ≥ {profile.known_override_ratio:g}× klatek „obcy”"
        )
        self.sensitivity_label.configure(text=f"Poziom {profile.level}: {profile.label}")
        self.sensitivity_details.configure(
            text=f"{profile.description}\n"
                 f"Próg rozpoznania ({selected.face_model}): {self.settings_service.face_threshold(selected):.3f} · "
                 f"pewność YOLO ≥ {profile.yolo_confidence:.2f} · ruch ≥ {profile.motion_min_area_ratio * 100:.2g}% kadru · "
                 f"alarm „obca osoba” po {profile.min_unknown_frames} kl. · „brak twarzy” po {profile.min_suspicious_frames} kl. · "
                 f"rozpoznany domownik: {override}"
        )

    def tick(self):
        if self._applying and self.monitoring.status_message:
            self.status_label.configure(text=self.monitoring.status_message, text_color=COLORS["warn"])

    def _save(self):
        if not self._is_admin():
            return
        if self.monitoring.state is MonitoringState.LOADING and not self._applying:
            self.status_label.configure(text="Modele AI jeszcze się ładują — spróbuj za chwilę.", text_color=COLORS["warn"])
            return

        new = self._selected()
        if new == self.settings_service.current:
            self.status_label.configure(text="Brak zmian.", text_color=COLORS["subtle"])
            return

        self._applying = True
        self.save_button.configure(state="disabled")
        self.status_label.configure(text="Stosowanie ustawień…", text_color=COLORS["warn"])

        def done(_, error):
            self._applying = False
            self.refresh()  # pokazuje faktycznie obowiązujące ustawienia (po ewentualnym wycofaniu)
            if error is not None:
                self.status_label.configure(text=str(error), text_color=COLORS["danger_text"])
            else:
                self.status_label.configure(text="Ustawienia zapisane i zastosowane.", text_color=COLORS["ok_text"])

        run_in_background(self, lambda: self.monitoring.apply_settings(new), done)
