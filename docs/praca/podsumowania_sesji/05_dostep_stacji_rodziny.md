# Podsumowanie sesji: model stacji i rodzin w systemie Guardian

## 1. Temat i cel

Rozmowa była analizą istniejącego kodu (Guardian.API i Guardian.Desktop). Odpowiadała na dwa pytania:

- ile stacji może mieć rodzina i co się stanie, gdy na stacji rodziny A zaloguje się użytkownik rodziny B;
- czy incydenty i filmy ze stacji B są widoczne na stacji A.

## 2. Co zostało zrobione

- **W kodzie nic nie zmieniono.** Tylko przeanalizowano istniejący kod.
- Przejrzane pliki:
  - `Guardian.Desktop/app/services/auth_service.py`: `ApiAuthService.login`, `adopt_session`
  - `Guardian.Desktop/app/api/session.py`: `UserSession`
  - `Guardian.Desktop/app/services/setup_service.py`: kreator, `pair()`
  - `Guardian.Desktop/app/services/incident_service.py`, `Guardian.Desktop/app/services/sync_service.py`
  - `Guardian.Desktop/app/api/device.py`: `DeviceApi`
  - `Guardian.API/Guardian.API/Services/DeviceServices.cs`: `PairAsync`
  - `Guardian.API/Guardian.API/Services/FamilyServices.cs`: `RequireMemberAsync`
  - kontrolery incydentów w `Guardian.API/Guardian.API/Controllers/`

## 3. Ustalenia o projekcie (stan obecny, nie decyzje podjęte w tej sesji)

- **Relacja 1:N.** Rodzina może mieć dowolnie wiele stacji, bo `PairAsync` nie ma limitu i sprawdza tylko rolę Admin. Każda stacja należy do jednej rodziny: `family_id` jest zapisane w `DeviceCredentials` przy parowaniu.
- **Logowanie na stacji tylko dla członków rodziny tej stacji.** `adopt_session` szuka rodziny stacji w `/me`. Jeśli jej nie ma, wylogowuje (unieważnia refresh token) i pokazuje komunikat „To konto nie należy do rodziny tej stacji”.
- **Dwie warstwy kontroli dostępu.** Desktop sprawdza członkostwo, a niezależnie od tego API w każdym endpoincie rodziny wywołuje `RequireMemberAsync` i zwraca 403. Obejście klienta nie daje więc dostępu do danych.
- **Użytkownik w kilku rodzinach** dostaje na stacji rolę z rodziny tej stacji i widzi tylko jej dane.
- **Monitoring działa niezależnie od zalogowanego użytkownika.** Stacja uwierzytelnia się kluczem urządzenia.
- **Stacja jest lokalnym rejestratorem swoich kamer.** Desktop pokazuje incydenty tylko z lokalnej bazy SQLite i z plików na dysku.
- **Synchronizacja incydentów idzie tylko ze stacji do API:** najpierw metadane, potem film, potem miniatura (`UploadState`: NEW → METADATA → VIDEO → DONE).
- **API zbiera incydenty całej rodziny** (`FamilyId` i `DeviceId`). Lista wszystkich incydentów i filmów (podpisany URL) jest dostępna przez `GET /api/v1/incidents`, czyli w aplikacji mobilnej Guardian.APP.

## 4. Wyniki

Brak danych: nie było pomiarów, metryk ani testów. Wnioski są jakościowe i opisane w punkcie 3.

## 5. Technologie

ASP.NET Core (C#), JWT z refresh tokenem (access token ważny 15 min), klucz API urządzenia, Python z `httpx` i CustomTkinter (`ctk`), SQLite. Wersje: brak danych.

## 6. Problemy i ograniczenia (wskazane, nie rozwiązane)

- Zmiana statusu albo usunięcie incydentu w aplikacji mobilnej nie dociera z powrotem na stację, bo stacja nie pobiera incydentów z API.
- Stacja A nie widzi incydentów stacji B.
- Gdy wysyłka filmu się nie uda (np. przekroczony limit rozmiaru i plik zostaje pominięty), film istnieje tylko na jednej stacji.

## 7. Otwarte kwestie

- Ewentualny widok incydentów z innych stacji rodziny w Desktopie (zaproponowany, bez decyzji).
- Ewentualna synchronizacja statusów i usunięć z API do stacji.

## 8. Źródła i literatura

Brak danych: w rozmowie nie padły żadne źródła zewnętrzne.

## 9. Rozdziały pracy

- **Architektura:** model rodzina–stacja (1:N), przepływ danych stacja → API → aplikacja mobilna.
- **Bezpieczeństwo i autoryzacja:** dwie warstwy kontroli, klucz urządzenia a JWT użytkownika.
- **Implementacja:** opis synchronizacji i kreatora parowania.
- **Wnioski i dalszy rozwój:** ograniczenia z punktu 6.

## Odpowiedzi na pytania

**a) Parametry i progi:** z tej rozmowy znane są tylko te zapisane w kodzie:

- access token ważny 15 min;
- okno „online” stacji: 3 min od ostatniego heartbeatu (`OnlineWindow`);
- 5 incydentów na jedną rundę synchronizacji (`INCIDENTS_PER_ROUND`).

Uzasadnienie tych wartości: brak danych.

**b) Sprzęt i warunki pomiarów:** brak danych, pomiarów nie było.

**c) Rysunki i diagramy warte dodania do pracy** (do przygotowania, w rozmowie ich nie było):

- Diagram relacji: Użytkownik ↔ Rodzina (rola) ↔ Stacja (1:N), incydent z `FamilyId` i `DeviceId`.
- Diagram sekwencji logowania na stacji: login → `/me` → sprawdzenie rodziny stacji → dostęp albo wylogowanie.
- Diagram przepływu incydentu: stacja (SQLite i pliki) → API (metadane, film, miniatura) → aplikacja mobilna.
- Tabela „kto co widzi”: stacja A / stacja B / aplikacja mobilna wobec incydentów A i B.

**d) Mocne i słabe strony**

- Mocne strony:
  - izolacja rodzin wymuszana przez serwer, a nie tylko przez klienta;
  - monitoring niezależny od logowania;
  - stacja działa offline jako lokalny rejestrator, a wysyłka jest ponawiana;
  - dowolna liczba stacji w rodzinie.
- Słabe strony:
  - brak synchronizacji z API do stacji, przez co statusy mogą się rozjechać;
  - stacja nie daje widoku całej rodziny;
  - ryzyko, że film zostanie tylko lokalnie, jeśli wysyłka się nie uda.
