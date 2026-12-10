# Guardian Desktop

Moduł desktopowy systemu monitoringu (centrum zarządzania). Lokalnie analizuje obraz z kamer:
wykrywa ruch, uruchamia YOLO (osoby i głowy), rozpoznaje twarze (DeepFace/SFace) i zapisuje
incydent z nagraniem, gdy pojawi się obca osoba albo osoba bez widocznej twarzy.

Etap obecny: stacja jest podłączona do **Guardian.API** — konta, rodziny i profile twarzy są na serwerze,
a desktop wysyła incydenty z nagraniami i pobiera zmiany w bazie twarzy. Lokalna baza SQLite to cache
(rozpoznawanie działa offline) i kolejka wysyłki. Kolejny etap: aplikacja mobilna.

## Uruchomienie

```bash
pip install -r requirements.txt
python main.py          # (run_mockup.py to alias)
python -m pytest tests  # testy logiki bez ładowania modeli
```

Przy pierwszym uruchomieniu (brak `data/device.json`) startuje **kreator konfiguracji**:

1. adres serwera (domyślnie `http://localhost:5138` — profil `http` Guardian.API) i sprawdzenie `GET /health`,
2. logowanie albo założenie konta,
3. wybór rodziny (wymagana rola Owner/Admin) albo utworzenie nowej,
4. parowanie stacji — klucz `gdk_…` trafia do Menedżera poświadczeń Windows (`keyring`),
5. import danych lokalnych: osoby ze „Znanych twarzy” → profile w API (osoba bez konta albo domownik
   z kontem), zdjęcia wysyłane z istniejącymi wektorami; opcjonalnie historia zdarzeń.
   Lokalne konta nie są przenoszone (hasła nie trafiają do serwera),
6. wysłanie listy kamer i ustawień AI, start synchronizacji.

Kolejne uruchomienia: logowanie kontem z API (członek rodziny stacji). Monitoring startuje razem
z aplikacją (modele ładują się w tle ok. 10 s) i działa niezależnie od logowania i połączenia z serwerem.

### Praca z API i tryb offline

- **Dwie tożsamości:** klucz stacji (wątki w tle: incydenty, twarze, heartbeat, kamery, ustawienia)
  i sesja użytkownika (JWT tylko w pamięci, odświeżany automatycznie) dla ekranów zarządzania.
- **`SyncService`** (wątek w tle, pętla co 5 s): heartbeat co 60 s, wysyłka incydentów w etapach
  metadane → nagranie → miniatura (każdy etap idempotentny dzięki UUID v7 nadawanemu lokalnie),
  kolejka zmian `outbox` (kamery, ustawienia, status i usunięcie incydentu, usunięcie zdjęcia),
  synchronizacja twarzy co 30 s (`face-sync`, 304 bez zmian).
- **Bez połączenia** monitoring dalej nagrywa i rozpoznaje domowników; dane czekają lokalnie i są wysyłane
  po powrocie serwera (backoff 2 s → 5 min). Odpowiedź 4xx odracza element o godzinę (bez zapętlania).
- **Zdjęcia z API w stanie `Pending`** (np. z aplikacji mobilnej) stacja przetwarza tym samym potokiem
  (YOLO → wycięcie głowy → DeepFace → warianty) i odsyła wynik; po zmianie modelu uzupełnia brakujące wektory.
- **Odłączenie stacji** w API (`DELETE /families/{id}/devices/{deviceId}` albo wymiana klucza) → komunikat
  i powrót do kreatora; dane lokalne zostają.
- Stan połączenia i liczba elementów w kolejce są widoczne w panelu głównym, a stan wysyłki — przy każdym
  zdarzeniu na ekranie „Zdarzenia”.
- Migracja lokalnej bazy (v4 → v5) zostawia kopię `data/guardian.db.v4.bak`; nowa baza powstaje od razu jako v5.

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
│   ├── api/                    # klient Guardian.API: client, session (JWT), device (klucz stacji),
│   │                           #   credentials (keyring), connection, dto, errors
│   ├── bootstrap.py            # składanie zależności (AppContext)
│   ├── config/settings.py      # wszystkie progi i ścieżki
│   ├── models/                 # Camera, Incident, Person/FaceSample, User
│   ├── repositories/           # interfejsy + implementacje SQLite/JSON
│   ├── services/
│   │   ├── monitoring_service.py  # wątki kamer (przechwytywanie + analiza)
│   │   ├── event_tracker.py       # klatki → zdarzenie → decyzja: zgłosić / zignorować
│   │   ├── clip_recorder.py       # nagrania z buforem sprzed zdarzenia
│   │   ├── incident_service.py    # zapis incydentu + miniatura
│   │   ├── alert_service.py       # powiadomienie w oknie (telefony powiadamia API)
│   │   ├── face_service.py        # lokalny cache bazy twarzy + dodawanie zdjęć
│   │   ├── family_face_service.py # profile twarzy w API (osoba bez konta / domownik)
│   │   ├── face_sync.py           # migawka z API → cache, wysyłka i przetwarzanie zdjęć
│   │   ├── sync_service.py        # wątek synchronizacji (incydenty, outbox, twarze, heartbeat)
│   │   ├── setup_service.py       # kreator: serwer, konto, rodzina, parowanie, import
│   │   ├── auth_service.py        # logowanie kontem z API, rola w rodzinie stacji
│   │   ├── user_service.py        # członkowie rodziny i zaproszenia (API)
│   │   └── camera_service.py      # rejestr kamer
│   ├── renderers/overlay.py    # rysowanie wyników AI na klatce
│   ├── utils/
│   └── views/                  # ekrany customtkinter (main_window.py = okno główne)
├── core/logger.py
├── data/                       # dane lokalne (baza, nagrania, miniatury, twarze, logi)
├── models/                     # 4 modele YOLO Person&Head z benchmarku: yolo26m (domyślny), yolov8m, yolo26s, yolov8n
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
   `SyncService` wysyła go do API, które powiadamia domowników.
   Na ekranie „Zdarzenia” można odtworzyć nagranie i oznaczyć zdarzenie (potwierdzone / fałszywy alarm).

## Ustawienia AI (ekran „Ustawienia”, zapis w `data/app_settings.json`)

- **Czułość 1–5** (`app/config/sensitivity.py`) — skaluje próg rozpoznania twarzy, pewność YOLO,
  próg ruchu i liczbę klatek potrzebnych do alarmu. Od poziomu ≤ 4 działa reguła większości:
  jeśli wszystkie osoby w zdarzeniu zostały rozpoznane jako domownicy, a klatek „domownik” jest
  odpowiednio więcej niż „obcy”, zdarzenie jest ignorowane (ta sama osoba bywa chwilami uznana za obcą).
- **Rozpoznawanie twarzy** — zawsze SFace (`FACE_MODEL`, `FACE_THRESHOLD = 0,34` w `app/config/settings.py`),
  bez wyboru w aplikacji. W benchmarku ChokePoint był najlepszy w nocy, najlepszy lub drugi w dzień i najszybszy;
  inne modele były wyraźnie gorsze (Facenet512 w nocy przyjmował 77–91% obcych jako domowników).
  Próg dobrano na zapisanych odległościach (próg z DeepFace, 0,593, przyjmował 95% obcych).
  Baza (v5) trzyma tylko embeddingi SFace; migracja z v4 usuwa wektory innych modeli (kopia: `guardian.db.v4.bak`),
  a brakujące embeddingi monitoring liczy przy starcie ze zdjęć w `data/faces`. Bazy starsze niż v4 nie są obsługiwane.
- **Model YOLO** — jeden model na całą dobę (dzień i noc), wybierany z 4 modeli z preselekcji benchmarku ChokePoint
  (`YOLO_MODELS` w `app/config/settings.py`): **yolo26m** (domyślny), **yolov8m**, **yolo26s** (kompromis),
  **yolov8n** (najszybszy, dla CPU). Jeśli model ma wersję po fine-tuningu na mieszance zdjęć dziennych i nocnych
  (`../models/YOLO/<model>-night_*/weights/best.pt`, notatniki `scripts/YOLO/YOLO_Night_FineTuning*.ipynb`),
  aplikacja oferuje ją zamiast modelu bazowego (najnowszą, np. V2 przed V1); bez niej — model bazowy z `models/`.
  Osobnego modelu nocnego i przełączania dzień/noc nie ma (od 8.12.2026); funkcja `is_night_frame`
  w `ai/yolo_detector.py` została, ale aplikacja jej nie używa. Pozostałe modele z części badawczej
  (yolo11, yolov10) nie są w aplikacji. Klasy osoby/głowy są odczytywane z nazw w modelu. Stare identyfikatory
  (`best.pt`, nazwy folderów z `models/YOLO`, np. `yolo26m_V1_…`) są przy wczytaniu ustawień zamieniane na model
  oferowany dla danej rodziny (np. `yolo26m-night_V1_…`); dawne pole `night_yolo_model` jest ignorowane.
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
