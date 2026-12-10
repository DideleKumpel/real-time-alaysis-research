# 07. Naprawa ścieżek zdjęć twarzy w bazie SQLite (Guardian.Desktop)

## 1. Temat i cel

Aplikacja desktopowa Guardian.Desktop (Python, customtkinter) przestała działać w widoku twarzy (`faces_view`) po przeniesieniu projektu do innego katalogu. Celem była naprawa ścieżek zapisanych w lokalnej bazie SQLite i doinstalowanie brakującej biblioteki `pi-heif`.

## 2. Co zostało zrobione

- Kopia zapasowa bazy: `Guardian.Desktop/data/guardian.db.bak-20261116214855` (oryginał: `Guardian.Desktop/data/guardian.db`, ścieżka zdefiniowana w `Guardian.Desktop/app/config/settings.py` jako `DATA_DIR / "guardian.db"`).
- Przeszukanie wszystkich kolumn wszystkich tabel pod kątem starego katalogu projektu. Stare ścieżki bezwzględne znalazły się w trzech kolumnach:
  - `face_samples.image_path` – 6 wierszy (np. `...\Guardian.Desktop\data\faces\person_1\a41825babe09.jpg`),
  - `incidents.video_path` – 5 wierszy (nagrania `data\recordings\cam-2_*.mp4`),
  - `incidents.thumbnail_path` – 5 wierszy (miniatury `data\thumbnails\cam-2_*.jpg`).
- Aktualizacja SQL (`UPDATE ... SET kol = replace(kol, stary, nowy)`) zamieniająca prefiks `C:\Users\Dawid\Desktop\praca inzynierska` na `C:\Users\Dawid\Desktop\studia\praca inzynierska`. Zaktualizowano łącznie 16 wierszy.
- Sprawdzenie plików JSON w `Guardian.Desktop/data/` (`camera_registry.json`, `device.json`) – nie zawierały starych ścieżek.
- Instalacja `pi-heif` dla Pythona 3.11 uruchamiającego aplikację (`C:\Users\Dawid\AppData\Local\Programs\Python\Python311`).
- Kod aplikacji nie był zmieniany, nic nie było commitowane.

## 3. Kluczowe decyzje projektowe

- Naprawa danych zamiast zmiany kodu: najszybsze przywrócenie działania, bez ingerencji w repozytoria (`face_repository.py`, `incident_repository.py`).
- Kopia zapasowa przed modyfikacją bazy, aby zmiana była odwracalna.
- Instalacja `pi-heif` mimo że był to tylko objaw: błąd `ModuleNotFoundError: pi_heif` pojawiał się, bo Ultralytics podmienia `Image.open` i przy brakującym pliku próbuje dekodera HEIF. Biblioteka usuwa ten mylący błąd.
- Rozważona, ale niewdrożona (zostawiona do decyzji użytkownika): zapisywanie w bazie ścieżek względnych do `data\`.

## 4. Wyniki

- 16/16 ścieżek po aktualizacji wskazuje na istniejące pliki (sprawdzone `os.path.exists`).
- `pi-heif` w wersji 1.4.0 importuje się poprawnie.
- Pomiarów wydajności nie wykonywano – brak danych.

## 5. Technologie

- Python 3.11, moduł `sqlite3`, SQLite.
- customtkinter (GUI aplikacji desktopowej).
- Ultralytics (YOLO) – wersja: brak danych.
- Pillow / `pi-heif` 1.4.0.

## 6. Problemy i rozwiązania

- **Problem:** baza przechowywała bezwzględne ścieżki do plików ze starej lokalizacji projektu; po przeniesieniu katalogu widok twarzy rzucał wyjątek.
  **Rozwiązanie:** podmiana prefiksu ścieżek w SQL.
- **Problem:** mylący błąd `ModuleNotFoundError: pi_heif` (skutek uboczny łatki Ultralytics na `Image.open`).
  **Rozwiązanie:** instalacja `pi-heif`.

## 7. Niedokończone / otwarte

- Przejście na ścieżki względne (względem `DATA_DIR`) w bazie, aby przeniesienie projektu nie psuło danych. Niewdrożone.
- Nie zweryfikowano ręcznie uruchomienia aplikacji po naprawie (sugerowano użytkownikowi ponowne uruchomienie).

## 8. Źródła

Brak danych – w rozmowie nie padły żadne źródła ani linki.

## 9. Przydatność dla rozdziałów pracy

- **Implementacja / architektura:** sposób przechowywania danych lokalnych (SQLite + pliki w `data\faces`, `data\recordings`, `data\thumbnails`).
- **Wnioski / ograniczenia:** przykład problemu z przenośnością przy ścieżkach bezwzględnych i argument za ścieżkami względnymi.

## Odpowiedzi na pytania

**a) Parametry/progi/konfiguracje:** nie zmieniano żadnych progów. Jedyna „konfiguracja” to nowy prefiks ścieżek `C:\Users\Dawid\Desktop\studia\praca inzynierska`.

**b) Sprzęt i warunki pomiarów:** brak danych (Windows 11, Python 3.11; pomiarów nie było).

**c) Rysunki/tabele/zrzuty:** brak w rozmowie. Ewentualnie można zrobić tabelę „tabela – kolumna – liczba poprawionych wierszy” (`face_samples.image_path` 6, `incidents.video_path` 5, `incidents.thumbnail_path` 5).

**d) Mocne i słabe strony:**
- Mocne: prosta, lokalna baza SQLite i pliki na dysku; awarię dało się naprawić jednym zapytaniem SQL bez utraty danych.
- Słabe: bezwzględne ścieżki w bazie wiążą dane z konkretną lokalizacją projektu; mylący komunikat błędu (pi_heif) utrudniał diagnozę.
