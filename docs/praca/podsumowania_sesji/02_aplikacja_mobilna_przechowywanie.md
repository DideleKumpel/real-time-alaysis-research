# Podsumowanie sesji: dane aplikacji mobilnej, migracja środowiska, porządki w repo

> Uwaga: ta sesja dotyczyła głównie spraw technicznych i organizacyjnych repozytorium.
> Nie było w niej badań, pomiarów ani analizy wyników, więc w wielu punktach jest „brak danych”.

## 1. Temat i cel
- Ustalenie, jakie dane przechowuje aplikacja mobilna Guardian.APP.
- Przeniesienie lokalnego środowiska (API, baza, nagrania, stacja desktopowa) na laptopa.
- Uporządkowanie repozytorium: commity, `.gitignore` i brakujący w gicie kod API.

## 2. Co zostało zrobione
- **Analiza danych w aplikacji mobilnej** (bez zmian w kodzie). Kluczowe miejsca: `Guardian.APP/Services/PlatformServices.cs`, `ThemeService.cs`, `Guardian.APP.Core/Session/SessionService.cs`, `PushRegistration.cs`.
- **Paczka migracyjna** `guardian-migracja-2026-11-16.zip` (452 MB) zawiera:
  - `appsettings.Local.json` i `Guardian.API/Guardian.API/storage/`,
  - `Guardian.Desktop/data/`,
  - dump bazy PostgreSQL (`pg_dump -F c`) i klucz stacji z keyringa Windows,
  - skrypt `_migracja/przywroc.ps1` oraz `README.txt`.
- **Commity:**
  - `f823a66`: benchmark ChokePoint (`scripts/Benchmark_ChokePoint/`): 21 skryptów `.py`, raporty `RAPORT.md` / `KOMPONENTY_RAPORT.md`, tabele CSV, pliki `meta.json`, `estimate.json`, `pomiar_*.json` oraz nowy `.gitignore`. Bez wykresów, cache, plików `.npz` i surowych wyników.
  - `f5c7bbc`: wyższe progi klatek przed zgłoszeniem incydentu w `Guardian.Desktop/app/config/sensitivity.py`, `app/services/event_tracker.py` i `app/services/monitoring_service.py`.
  - `37b1195`: `.gitignore` z obrazami, cache Pythona i lokalnymi ustawieniami stacji.
  - `8075da8`: dodanie do repo kodu `Guardian.API/Guardian.API/Infrastructure/Storage/` (`FileUrlSigner.cs`, `IFileStorage.cs`, `ImageSignature.cs`, `LocalFileStorage.cs`) i poprawka `Guardian.API/.gitignore`.
- **Usunięte:** stare kopie skryptów benchmarku (`_backup_2026-11-14/`, `_incoming/`), wszystkie foldery `__pycache__` i `.pytest_cache`.
- **Prompt** z instrukcją postawienia środowiska na laptopie, z aplikacją mobilną na emulatorze Androida.

## 3. Kluczowe decyzje projektowe
- **Model przechowywania danych w aplikacji mobilnej:**
  - refresh token w `SecureStorage` (szyfrowany kluczem z Android Keystore),
  - access token (15 min) tylko w pamięci RAM,
  - adres serwera i motyw w `Preferences`,
  - brak lokalnej bazy: wszystkie dane biznesowe są pobierane z API.

  Tę architekturę opisaliśmy, a nie projektowaliśmy w tej sesji. Uzasadnienie wynika z komentarzy w kodzie: refresh token ma przetrwać restart aplikacji i być nieczytelny dla innych aplikacji, a access token nigdy nie trafia na dysk.
- **Migracja:** te same klucze JWT i Storage na nowym komputerze, żeby nadal działały tokeny i podpisane URL-e. Przeniesienie klucza stacji zamiast ponownego parowania, bo parowanie utworzyłoby w API drugie urządzenie.
- **Emulator:** adres `http://10.0.2.2:5138` wskazuje komputer, na którym działa emulator, więc adresu serwera nie trzeba zmieniać.
- **Benchmark w gicie:** tylko kod, raporty i tabele. Wykresy, cache i surowe dane są wykluczone jako możliwe do odtworzenia.
- **`.gitignore`:** reguły zakotwiczone do konkretnych folderów (`/Guardian.API/storage/`). Ogólna reguła `storage/` łapała na Windowsie także folder z kodem.

## 4. Wyniki
- **Nowe progi:** 8 klatek podejrzanych / 5 nieznanych domyślnie, zamiast 3/2.
- **Liczby widoczne w sesji** (fragment `results/estimate.json`):

  | Etap | Czas |
  |---|---|
  | odczyt klatki | ~2,92 ms |
  | przetwarzanie nocne | ~76,6 ms |
  | YOLO26m | ~11,69 ms/klatkę (ładowanie 4,82 s, 0,93 twarzy/klatkę) |
  | YOLO26s | ~8,15 ms/klatkę |

  Warunki pomiaru: brak danych.
- **Build:** `Guardian.API.slnx` zbudowany z czystej kopii repo: 0 błędów, 0 ostrzeżeń.
- Pozostałe metryki benchmarku (F1, TAR, fałszywe alarmy itd.) są w commitowanych raportach, ale nie były omawiane w sesji: brak danych.

## 5. Technologie
- **API:** .NET 10 (SDK 10.0.401), ASP.NET Core, EF Core (migracje), PostgreSQL 18.
- **Aplikacja mobilna:** .NET MAUI (`net10.0-android`, min. API 26), Firebase Cloud Messaging (push wyłączony, brak `google-services.json`).
- **Stacja desktopowa:** Python 3.11.9, YOLO (Ultralytics, modele YOLO26m/s, YOLO11, YOLOv8, YOLOv10 trenowane na własnych danych), DeepFace (Facenet512, ArcFace, Facenet, GhostFaceNet, SFace, VGG-Face), `keyring`, SQLite.
- **Zbiór danych:** ChokePoint (scenariusze P1E/P2E). Szczegóły i wersje: brak danych.

## 6. Problemy i rozwiązania
- **API nie kompilowało się po sklonowaniu.** Reguła `storage/` w `.gitignore` przy braku rozróżniania wielkości liter na Windowsie ignorowała `Infrastructure/Storage/`. Rozwiązanie: zakotwiczenie reguły, dodanie kodu do repo i weryfikacja buildu z czystej kopii.
- **Klucz stacji nie jest w żadnym pliku**, tylko w Menedżerze poświadczeń Windows. Został wyeksportowany do paczki, a skrypt przywracający usuwa go po użyciu.
- **Kopia zapasowa Androida:** w manifeście jest `allowBackup="true"`. Ustawienia mogą trafić do kopii, ale refresh token po przywróceniu jest nieczytelny. Kod to obsługuje: usuwa token i wymusza ponowne logowanie.
- **Hasło `postgres`** nie może być wpisane przez asystenta, więc ten krok użytkownik wykonuje ręcznie.

## 7. Niedokończone / otwarte
- Postawienie środowiska na laptopie nie było jeszcze testowane.
- Niezacommitowane: `Guardian.API/docs/` i `PODSUMOWANIE-PRAC.md` (decyzja użytkownika), `KOMPONENTY_RAPORT.docx`, lokalna zmiana `camera_registry.json`.
- Plik zip z sekretami należy usunąć po migracji.
- Uzasadnienie nowych progów (8/5) nie zostało w sesji poparte konkretnymi wynikami. Opis w commicie („po wynikach benchmarku”) to założenie, nie analiza z tej rozmowy.

## 8. Źródła i literatura
Brak danych: w rozmowie nie padły artykuły ani linki poza repozytorium GitHub projektu.

## 9. Przydatność dla rozdziałów pracy
- **Architektura / bezpieczeństwo:** model przechowywania tokenów (SecureStorage + Keystore, access token tylko w RAM), podpisane URL-e plików, klucz stacji w keyringu.
- **Implementacja:** progi czułości i logika zgłaszania incydentu, struktura projektu (API / Desktop / APP).
- **Wdrożenie / uruchomienie:** procedura migracji, wymagania środowiskowe, emulator.
- **Testy / wyniki:** tylko jako wskazanie, gdzie leżą raporty benchmarku. Same wyniki nie były tu analizowane.

## Odpowiedzi na pytania

### a) Parametry i progi
- Profile czułości 1–5 mają teraz progi (klatki podejrzane / nieznane):

  | Poziom | Próg | Wcześniej |
  |---|---|---|
  | 1 | 20/12 | 8/5 |
  | 2 | 12/8 | 5/3 |
  | 3 (domyślny) | 8/5 | 3/2 |
  | 4 | 5/3 | 2/2 |
  | 5 | 3/2 | 1/1 |

- Pozostałe parametry profili się nie zmieniły.
- Domyślne `MonitoringConfig`: `grace_seconds` = 3,0, `max_event_seconds` = 30,0, `known_override_ratio` = 1,0.
- Ustawienia stacji: czułość 3, model twarzy Facenet512, YOLO `yolo26m_V1_S10000_E150_IMG800`, augmentacja włączona.
- Uzasadnienie zmiany progów: brak danych (zob. pkt 7).

### b) Sprzęt i warunki pomiarów
Brak danych. W repo są pliki `pomiar_cpu.json` i `pomiar_gpu.json`, ale ich treść nie była omawiana.

### c) Materiały do pracy
- Wykresy benchmarku, wygenerowane, ale nie w gicie:
  - `01_f1_warunki.png`, `03_tar_warunki.png`, `04_falszywe_alarmy_warunki.png`, `05_head_recall.png` (scenariusz oświetlenia),
  - `01_czas_vs_liczba_twarzy.png` (scenariusz tłumu),
  - `K1_modele_twarzy.png`, `K2_yolo.png`, `K3_wplyw_wyciecia.png` (komponenty).
- Porównanie modeli YOLO w `models/YOLO/comperason/`, m.in. `wykres_mAP_vs_FPS.png`, `wykres_radar.png`, `tabela_zbiorcza.csv`.
- Do narysowania: diagram przepływu tokenów (logowanie → refresh token w Keystore → access token w RAM → odświeżanie) oraz schemat architektury API / Desktop / APP. Nie powstały w sesji.

### d) Mocne i słabe strony
- **Mocne:**
  - bezpieczne przechowywanie sekretów (Keystore, keyring, krótko żyjący access token),
  - aplikacja mobilna nie trzyma lokalnie danych wrażliwych,
  - konfigurowalne profile czułości,
  - powtarzalny benchmark z raportami.
- **Słabe:**
  - zdjęcia z aparatu i obrazy z serwera mogą zostawać w cache aplikacji (wynika z działania MAUI, nie zweryfikowane na urządzeniu),
  - `allowBackup="true"`,
  - push wyłączony,
  - migracja środowiska wymaga ręcznego przenoszenia sekretów,
  - próg zgłoszenia incydentu wydłuża czas reakcji w zamian za mniej fałszywych alarmów (kompromis niezmierzony w tej sesji).
