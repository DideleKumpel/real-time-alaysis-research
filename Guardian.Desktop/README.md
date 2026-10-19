# Guardian Desktop

Moduł desktopowy systemu monitoringu (centrum zarządzania). Lokalnie analizuje obraz z kamer:
wykrywa ruch, uruchamia YOLO (osoby i głowy), rozpoznaje twarze (DeepFace/Facenet) i zapisuje
incydent z nagraniem, gdy pojawi się obca osoba albo osoba bez widocznej twarzy.

Etap obecny: aplikacja działa samodzielnie (bez API) — dane w SQLite/JSON i plikach lokalnych.
Kolejne etapy: serwer API, potem aplikacja mobilna.

## Uruchomienie

```bash
pip install -r requirements.txt
python main.py          # (run_mockup.py to alias)
python -m pytest tests  # testy logiki bez ładowania modeli
```

Przy pierwszym uruchomieniu zakładane jest konto administratora. Monitoring startuje razem
z aplikacją (modele ładują się w tle ok. 10 s) i działa niezależnie od otwartego ekranu.

## Struktura katalogów

```text
Guardian.Desktop/
├── main.py                     # punkt wejścia (GUI)
├── ai/                         # warstwa AI — nie zależy od app/
│   ├── types.py                # Detection, FaceResult, Subject, FrameAnalysis, Verdict
│   ├── motion_detector.py      # różnica klatek, próg względny
│   ├── yolo_detector.py        # osoby (klasa 0) i głowy (klasa 1)
│   ├── face_embedder.py        # DeepFace → embedding
│   ├── face_matcher.py         # odległość kosinusowa do bazy znanych osób
│   └── pipeline.py             # ruch → YOLO → twarze → werdykt (per kamera)
├── app/
│   ├── bootstrap.py            # składanie zależności (AppContext)
│   ├── config/settings.py      # wszystkie progi i ścieżki
│   ├── models/                 # Camera, Incident, Person/FaceSample, User
│   ├── repositories/           # interfejsy + implementacje SQLite/JSON
│   ├── services/
│   │   ├── monitoring_service.py  # wątki kamer (przechwytywanie + analiza)
│   │   ├── event_tracker.py       # klatki → zdarzenie → decyzja: zgłosić / zignorować
│   │   ├── clip_recorder.py       # nagrania z buforem sprzed zdarzenia
│   │   ├── incident_service.py    # zapis incydentu + miniatura
│   │   ├── alert_service.py       # powiadomienia (teraz w UI, później przez API)
│   │   ├── face_service.py        # baza znanych twarzy
│   │   ├── auth_service.py        # logowanie, hasła PBKDF2
│   │   ├── user_service.py        # członkowie rodziny i role
│   │   └── camera_service.py      # rejestr kamer
│   ├── renderers/overlay.py    # rysowanie wyników AI na klatce
│   ├── utils/
│   └── views/                  # ekrany customtkinter (main_window.py = okno główne)
├── core/logger.py
├── data/                       # dane lokalne (baza, nagrania, miniatury, twarze, logi)
├── models/best.pt              # YOLO Person&Head
└── tests/
```

## Przepływ zdarzenia

1. Wątek przechwytywania czyta klatki w tempie kamery i trzyma ok. 3 s bufora (pre-event).
2. Wątek analizy bierze najnowszą klatkę: `MotionDetector` → przy ruchu (i dopóki widać osobę) YOLO.
3. Głowy są przypisywane do sylwetek; każda czytelna twarz jest porównywana z bazą znanych osób.
4. Werdykt klatki: `idle`, `motion`, `known`, `unknown` (obca twarz), `no_face` (osoba bez twarzy).
5. `IncidentEventTracker` otwiera zdarzenie przy pierwszej podejrzanej klatce (start nagrania)
   i zamyka je po 3 s bez osób lub po 30 s. Decyzja:
   - obca twarz w ≥ 2 klatkach → incydent „Obca osoba”,
   - wszystkie widoczne osoby rozpoznane jako domownicy → zdarzenie ignorowane, nagranie usuwane,
   - osoba bez twarzy w ≥ 3 klatkach → incydent „Osoba bez widocznej twarzy”.
6. Incydent (nagranie H.264, miniatura, metadane) trafia do SQLite, a `AlertService` pokazuje alert.
   Na ekranie „Zdarzenia” można odtworzyć nagranie i oznaczyć zdarzenie (potwierdzone / fałszywy alarm).

## Ustawienia AI (ekran „Ustawienia”, zapis w `data/app_settings.json`)

- **Czułość 1–5** (`app/config/sensitivity.py`) — skaluje próg rozpoznania twarzy, pewność YOLO,
  próg ruchu i liczbę klatek potrzebnych do alarmu. Od poziomu ≤ 4 działa reguła większości:
  jeśli wszystkie osoby w zdarzeniu zostały rozpoznane jako domownicy, a klatek „domownik” jest
  odpowiednio więcej niż „obcy”, zdarzenie jest ignorowane (ta sama osoba bywa chwilami uznana za obcą).
- **Model rozpoznawania twarzy** — Facenet512 (domyślny) lub Facenet. Embeddingi są trzymane osobno
  per model (`face_embeddings`), po zmianie baza jest przeliczana ze zdjęć w `data/faces`.
- **Model YOLO** — `models/*.pt` oraz modele wytrenowane w części badawczej (`../models/YOLO/*/weights/best.pt`),
  z metrykami z tabeli porównawczej. Klasy osoby/głowy są odczytywane z nazw w modelu.
- **Augmentacja** — przy rejestracji twarzy zapisywane są warianty: rozmycie, niska rozdzielczość,
  kompresja JPEG, przyciemnienie, szum (`ai/augmentation.py`). Przełącznik decyduje, czy biorą udział w porównaniu.

Test (19.10.2026; 6 zdjęć domownika z kamery 1, 12 klatek z kamery 0, 298 obcych z LFW):

| Model | Augmentacja | Rozpoznanie z kamery 0 | Obcy uznani za domownika |
|---|---|---|---|
| Facenet | nie / tak | 25% / 42% | 0% / 4% |
| Facenet512 | nie / tak | 58% / 75% | 0% / 0% |
| ArcFace (odrzucony) | nie / tak | 100% / 100% | 77% / 82% |

Zysk daje głównie wariant niskiej rozdzielczości; ArcFace wymaga wyrównanej twarzy, więc nie działa
na wycinkach głowy z YOLO.

## Przygotowanie pod API

Serwisy korzystają z interfejsów repozytoriów (`app/repositories/*` — `Protocol`). W etapie API
wystarczy dodać implementacje klienckie (np. `ApiIncidentRepository`) i podmienić je w `bootstrap.py`;
pole `Incident.synced` służy jako kolejka wysyłki nagrań na serwer.
