from tkinter import filedialog, messagebox

import customtkinter as ctk

from app.models.person import FaceSample, Person, PersonKind, SampleStatus
from app.models.user import Member
from app.renderers.overlay import draw_analysis
from app.services.auth_service import ApiAuthService, AuthError
from app.services.camera_service import CameraService
from app.services.face_service import FaceEnrollmentError, FaceService
from app.services.family_face_service import FamilyFaceService
from app.services.monitoring_service import MonitoringService
from app.services.user_service import ApiUserService
from app.views.components import (
    COLORS,
    PageView,
    action_button,
    build_back_footer,
    build_header,
    clear_label_image,
    frame_to_ctk_image,
    image_file_to_ctk_image,
    run_in_background,
)

PREVIEW_SIZE = (448, 252)
SAMPLE_SIZE = (96, 96)
SAMPLES_PER_ROW = 5
MODE_FAMILY = "Osoba bez konta"
MODE_MEMBER = "Domownik z kontem"
NO_MEMBERS = "(brak domowników z kontem)"
NO_MEMBERS_ERROR = "(nie udało się pobrać domowników)"


class FacesView(PageView):
    """Baza znanych twarzy (domowników), których pojawienie się system ignoruje.

    Osoby są profilami twarzy w API (wymagają połączenia); zdjęcia działają od razu lokalnie
    i są wysyłane w tle.
    """

    tick_interval_ms = 100

    def __init__(
        self,
        parent,
        on_back,
        face_service: FaceService,
        family_faces: FamilyFaceService,
        user_service: ApiUserService,
        auth_service: ApiAuthService,
        camera_service: CameraService,
        monitoring: MonitoringService,
    ):
        super().__init__(parent)
        self.face_service = face_service
        self.family_faces = family_faces
        self.user_service = user_service
        self.auth_service = auth_service
        self.camera_service = camera_service
        self.monitoring = monitoring
        self.selected_person: Person | None = None
        self._member_choices: dict[str, Member] = {}
        self._camera_choices: dict[str, str] = {}
        self._busy = False

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        build_header(self, "Znane twarze", "Dodaj domowników — ich pojawienie się na kamerze nie wywoła alarmu. Najlepiej 3–5 zdjęć na osobę.")

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.grid(row=1, column=0, sticky="nsew", padx=20, pady=4)
        body.grid_columnconfigure(1, weight=1)
        body.grid_rowconfigure(0, weight=1)

        self._build_person_list(body)
        self._build_details(body)

        build_back_footer(self, on_back, row=2)

    # --- budowa UI ----------------------------------------------------------------

    def _build_person_list(self, parent):
        left = ctk.CTkFrame(parent, fg_color=COLORS["panel"], corner_radius=16, width=320)
        left.grid(row=0, column=0, sticky="nsw", padx=(0, 10))
        left.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(left, text="Osoby", font=ctk.CTkFont(size=18, weight="bold"), text_color=COLORS["text"]).grid(
            row=0, column=0, padx=16, pady=(14, 6), sticky="w"
        )
        self.persons_list = ctk.CTkScrollableFrame(left, fg_color=COLORS["panel_alt"], width=280)
        self.persons_list.grid(row=1, column=0, padx=12, pady=4, sticky="nsew")

        self.form = ctk.CTkFrame(left, fg_color="transparent")
        self.form.grid(row=2, column=0, padx=12, pady=(8, 14), sticky="ew")
        self.form.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(self.form, text="Nowa osoba", text_color=COLORS["muted"]).grid(row=0, column=0, sticky="w")
        self.mode = ctk.CTkSegmentedButton(self.form, values=[MODE_FAMILY, MODE_MEMBER], command=self._switch_mode)
        self.mode.set(MODE_FAMILY)
        self.mode.grid(row=1, column=0, sticky="ew", pady=4)
        self.name_entry = ctk.CTkEntry(self.form, placeholder_text="Imię, np. Babcia Anna")
        self.name_entry.grid(row=2, column=0, sticky="ew", pady=4)
        self.name_entry.bind("<Return>", lambda event: self._add_person())
        self.member_menu = ctk.CTkOptionMenu(self.form, values=[NO_MEMBERS])
        self.add_person_button = action_button(self.form, "Dodaj osobę", self._add_person, "#16a34a", width=280)
        self.add_person_button.grid(row=3, column=0, sticky="ew", pady=4)

    def _build_details(self, parent):
        right = ctk.CTkFrame(parent, fg_color=COLORS["panel"], corner_radius=16)
        right.grid(row=0, column=1, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(3, weight=1)

        top = ctk.CTkFrame(right, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=16, pady=(14, 4))
        top.grid_columnconfigure(0, weight=1)
        self.person_title = ctk.CTkLabel(top, text="Wybierz osobę z listy", font=ctk.CTkFont(size=20, weight="bold"), text_color=COLORS["text"])
        self.person_title.grid(row=0, column=0, sticky="w")
        self.person_info = ctk.CTkLabel(top, text="", text_color=COLORS["muted"])
        self.person_info.grid(row=1, column=0, sticky="w")
        self.delete_person_button = action_button(top, "Usuń osobę", self._delete_person, COLORS["danger"])
        self.delete_person_button.grid(row=0, column=1, rowspan=2)

        capture = ctk.CTkFrame(right, fg_color=COLORS["panel_alt"], corner_radius=12)
        capture.grid(row=1, column=0, sticky="ew", padx=16, pady=8)
        self.preview = ctk.CTkLabel(capture, text="", width=PREVIEW_SIZE[0], height=PREVIEW_SIZE[1], fg_color="#020617",
                                    text_color=COLORS["subtle"])
        self.preview.grid(row=0, column=0, rowspan=4, padx=12, pady=12)

        ctk.CTkLabel(capture, text="Kamera", text_color=COLORS["muted"]).grid(row=0, column=1, padx=12, pady=(12, 0), sticky="sw")
        self.camera_menu = ctk.CTkOptionMenu(capture, values=["—"], width=220)
        self.camera_menu.grid(row=1, column=1, padx=12, sticky="nw")
        self.capture_button = action_button(capture, "Zrób zdjęcie z kamery", self._capture_from_camera, COLORS["primary"], width=220)
        self.capture_button.grid(row=2, column=1, padx=12, pady=6, sticky="nw")
        self.files_button = action_button(capture, "Dodaj zdjęcia z plików…", self._add_from_files, COLORS["neutral"], width=220)
        self.files_button.grid(row=3, column=1, padx=12, pady=(0, 12), sticky="nw")

        self.status_label = ctk.CTkLabel(right, text="", text_color=COLORS["ok_text"], wraplength=700, justify="left")
        self.status_label.grid(row=2, column=0, padx=16, sticky="w")

        self.samples_frame = ctk.CTkScrollableFrame(right, fg_color=COLORS["panel_alt"], label_text="Zdjęcia twarzy")
        self.samples_frame.grid(row=3, column=0, sticky="nsew", padx=16, pady=(4, 16))

    # --- odświeżanie ------------------------------------------------------------

    def _is_admin(self) -> bool:
        user = self.auth_service.current_user
        return user is not None and user.is_admin

    def refresh(self):
        cameras = self.camera_service.list_cameras()
        self._camera_choices = {camera.name: camera.id for camera in cameras}
        values = list(self._camera_choices) or ["—"]
        self.camera_menu.configure(values=values)
        if self.camera_menu.get() not in values:
            self.camera_menu.set(values[0])

        if self._is_admin():
            self.form.grid()
            self._load_members()
        else:
            self.form.grid_remove()
            self._set_status("Podgląd — osoby i zdjęcia może dodawać tylko administrator.")
        self._refresh_person_list()

    def _load_members(self):
        """Wszyscy domownicy z kontem (z API, w tle). Profil mógł już powstać, np. po zgodzie w aplikacji mobilnej —
        wtedy wybór otwiera istniejący profil zamiast tworzyć nowy."""
        def done(members, error):
            if error is not None:
                self._member_choices = {}
                values = [NO_MEMBERS_ERROR]
                if self.mode.get() == MODE_MEMBER:
                    self._set_status(f"Nie udało się pobrać listy domowników: {error}", error=True)
            else:
                # bez profilu najpierw — tych zwykle szukamy
                ordered = sorted(members, key=lambda m: m.has_face_profile)
                self._member_choices = {
                    f"{m.full_name} ({m.email})" + (" · ma już profil" if m.has_face_profile else ""): m for m in ordered
                }
                values = list(self._member_choices) or [NO_MEMBERS]
            self.member_menu.configure(values=values)
            self.member_menu.set(values[0])

        run_in_background(self, self.user_service.list_members, done)

    def _switch_mode(self, mode: str):
        if mode == MODE_MEMBER:
            self.name_entry.grid_remove()
            self.member_menu.grid(row=2, column=0, sticky="ew", pady=4)
        else:
            self.member_menu.grid_remove()
            self.name_entry.grid()

    def _refresh_person_list(self):
        for child in self.persons_list.winfo_children():
            child.destroy()

        persons = self.face_service.list_persons()
        if self.selected_person is not None:
            self.selected_person = next((p for p in persons if p.id == self.selected_person.id), None)

        if not persons:
            ctk.CTkLabel(self.persons_list, text="Brak znanych osób —\nkażda twarz będzie traktowana jako obca.",
                         text_color=COLORS["warn"], justify="left").pack(padx=8, pady=12, anchor="w")

        for person in persons:
            selected = self.selected_person is not None and person.id == self.selected_person.id
            badge = " 👤" if person.kind is PersonKind.USER else ""
            local = " · tylko lokalnie" if person.remote_id is None else ""
            ctk.CTkButton(
                self.persons_list,
                text=f"{person.name}{badge}   ·   zdjęć: {person.sample_count}{local}",
                anchor="w",
                height=34,
                fg_color=COLORS["primary"] if selected else COLORS["panel"],
                hover_color=COLORS["primary_hover"],
                text_color=COLORS["danger_text"] if person.sample_count == 0 else COLORS["text"],
                command=lambda p=person: self._select_person(p),
            ).pack(fill="x", padx=4, pady=3)

        self._refresh_details()

    def _refresh_details(self):
        for child in self.samples_frame.winfo_children():
            child.destroy()

        person = self.selected_person
        editable = person is not None and not self._busy and self._is_admin()
        for button in (self.capture_button, self.files_button, self.delete_person_button):
            button.configure(state="normal" if editable else "disabled")
        self.add_person_button.configure(state="disabled" if self._busy else "normal")

        if person is None:
            self.person_title.configure(text="Wybierz osobę z listy")
            self.person_info.configure(text="")
            return

        kind = "domownik z kontem" if person.kind is PersonKind.USER else "osoba bez konta"
        self.person_title.configure(text=person.name)
        self.person_info.configure(
            text=f"{kind} · zdjęć przyjętych: {person.sample_count}"
            + (" · dodaj zdjęcie, inaczej osoba nie będzie rozpoznawana" if person.sample_count == 0 else "")
        )

        for index, sample in enumerate(self.face_service.list_samples(person.id)):
            self._build_sample(index, sample)

    def _build_sample(self, index: int, sample: FaceSample):
        cell = ctk.CTkFrame(self.samples_frame, fg_color=COLORS["panel"], corner_radius=10)
        cell.grid(row=index // SAMPLES_PER_ROW, column=index % SAMPLES_PER_ROW, padx=6, pady=6)
        image = image_file_to_ctk_image(sample.image_path, SAMPLE_SIZE)
        ctk.CTkLabel(cell, text="" if image else sample.source, image=image, width=SAMPLE_SIZE[0], height=SAMPLE_SIZE[1],
                     text_color=COLORS["subtle"]).pack(padx=6, pady=(6, 2))

        if sample.status is SampleStatus.REJECTED:
            note, color = f"odrzucone: {sample.rejection_reason or ''}", COLORS["danger_text"]
        elif sample.status is SampleStatus.PENDING:
            note, color = "oczekuje na analizę", COLORS["warn"]
        elif not sample.synced:
            note, color = "czeka na wysłanie", COLORS["subtle"]
        else:
            note, color = "", COLORS["subtle"]
        if note:
            ctk.CTkLabel(cell, text=note, text_color=color, wraplength=SAMPLE_SIZE[0], font=ctk.CTkFont(size=11)).pack(padx=6)
        if self._is_admin():
            action_button(cell, "Usuń", lambda s=sample.id: self._delete_sample(s), COLORS["danger"], width=SAMPLE_SIZE[0]).pack(padx=6, pady=(2, 6))

    def tick(self):
        camera_id = self._camera_choices.get(self.camera_menu.get())
        snapshot = self.monitoring.snapshot(camera_id) if camera_id else None
        if snapshot is None or snapshot.frame is None:
            clear_label_image(self.preview, "brak obrazu z kamery")
            return
        image = frame_to_ctk_image(draw_analysis(snapshot.frame, snapshot.analysis), PREVIEW_SIZE)
        self.preview.configure(image=image, text="")
        self.preview.image = image

    # --- akcje ---------------------------------------------------------------------

    def _set_status(self, text: str, error: bool = False):
        self.status_label.configure(text=text, text_color=COLORS["danger_text"] if error else COLORS["ok_text"])

    def _select_person(self, person: Person):
        self.selected_person = person
        self._set_status("")
        self._refresh_person_list()

    def _add_person(self):
        if self.mode.get() == MODE_MEMBER:
            member = self._member_choices.get(self.member_menu.get())
            if member is None:
                self._set_status("Brak domowników z kontem do wyboru (albo brak połączenia z serwerem).", error=True)
                return
            # dla domownika z istniejącym profilem API zwraca ten profil — wtedy po prostu go otwieramy
            task = lambda: self.family_faces.create_member_person(member)
        else:
            name = self.name_entry.get()
            task = lambda: self.family_faces.create_family_person(name)

        def describe(person):
            self.name_entry.delete(0, "end")
            self.selected_person = person
            if self.mode.get() == MODE_MEMBER:
                self._load_members()
                if member.has_face_profile:
                    return f"{person.name} ma już profil twarzy — otwarto go. Możesz dodać kolejne zdjęcia."
            return f"Dodano osobę {person.name}. Teraz dodaj zdjęcia twarzy."

        self._run(task, describe, "Tworzenie profilu na serwerze…")

    def _delete_person(self):
        person = self.selected_person
        if person is None or not messagebox.askyesno("Usuń osobę", f"Usunąć „{person.name}” i wszystkie zdjęcia twarzy?", parent=self):
            return

        def describe(_):
            self.selected_person = None
            return f"Usunięto osobę {person.name}."

        self._run(lambda: self.family_faces.delete_person(person), describe, "Usuwanie…")

    def _delete_sample(self, sample_id: int):
        self.face_service.delete_sample(sample_id)
        self._refresh_person_list()

    def _capture_from_camera(self):
        person = self.selected_person
        camera_id = self._camera_choices.get(self.camera_menu.get())
        frame = self.monitoring.latest_frame(camera_id) if camera_id else None
        if person is None or frame is None:
            self._set_status("Brak obrazu z wybranej kamery.", error=True)
            return
        self._run(lambda: self.face_service.add_sample_from_frame(person.id, frame.copy()),
                  lambda _: f"Dodano zdjęcie twarzy dla {person.name}.")

    def _add_from_files(self):
        person = self.selected_person
        if person is None:
            return
        paths = filedialog.askopenfilenames(
            parent=self, title="Wybierz zdjęcia twarzy", filetypes=[("Obrazy", "*.jpg *.jpeg *.png *.bmp *.webp")]
        )
        if not paths:
            return

        def describe(result):
            added, errors = result
            message = f"Dodano zdjęć: {added}/{len(paths)}."
            return message + ("\n" + "\n".join(errors) if errors else "")

        self._run(lambda: self.face_service.add_samples_from_files(person.id, paths), describe)

    def _run(self, task, describe, busy_text: str = "Analiza twarzy…"):
        """Analiza twarzy i wywołania API działają w tle, żeby nie blokować okna."""
        self._busy = True
        self._set_status(busy_text)
        self._refresh_details()

        def done(result, error):
            self._busy = False
            if isinstance(error, (FaceEnrollmentError, AuthError)):
                self._set_status(str(error), error=True)
            elif error is not None:
                self._set_status(f"Nieoczekiwany błąd: {error}", error=True)
            else:
                message = describe(result)
                self._set_status(message, error=message.startswith("Dodano zdjęć: 0/"))
            self._refresh_person_list()

        run_in_background(self, task, done)
