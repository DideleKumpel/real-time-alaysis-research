# Guardian.API — plan implementacji

Plan budowy API z podziałem na dwóch klientów: **aplikację desktopową** (stacja z kamerami
i centrum zarządzania rodziną) oraz **aplikację mobilną** (zwykły członek rodziny).
Kolejność: najpierw API dla desktopu, potem podłączenie Guardian.Desktop, na końcu API dla telefonu.

Projekt bazy, uprawnienia i przepływy opisuje [database-design.md](database-design.md). Ten plik
na nim bazuje i nie powtarza schematu tabel. Szczegółowa instrukcja etapów 1–2 (endpointy, wymagania, testy):
[etap-1-2-instrukcja.md](etap-1-2-instrukcja.md).

---

## 0. Stan wyjściowy (gotowe)

- Projekt ASP.NET Core (.NET 10) ze strukturą `Controllers / Services / Repositories / Models / Data`.
- PostgreSQL 18, baza `guardian`; connection string w `appsettings.Local.json` (poza gitem).
- EF Core + Npgsql, nazwy `snake_case`, migracja `InitialCreate` z 16 tabelami.

---

## 1. Zasady wspólne dla całego API

| Temat | Ustalenie |
|---|---|
| Ścieżki | prefiks `/api/v1/...` |
| Uwierzytelnianie użytkownika | JWT: access token 15 min + refresh token 30 dni z rotacją (tabela `refresh_tokens`, w bazie tylko hash) |
| Uwierzytelnianie stacji | nagłówek `X-Device-Key`; klucz wydawany raz przy parowaniu, w bazie tylko hash SHA-256 |
| Polityki autoryzacji | `User`, `FamilyMember`, `FamilyAdmin` (Admin/Owner w danej rodzinie), `Device` |
| Hasła | `PasswordHasher<User>` z ASP.NET Core Identity (PBKDF2), bez pełnego Identity |
| Kontrakt | DTO w `Models/Dtos`; encje nigdy nie wychodzą z API |
| Walidacja | atrybuty DataAnnotations / FluentValidation, błędy jako `ProblemDetails` (RFC 9457) |
| Błędy | globalny handler wyjątków → `ProblemDetails`; zasób spoza rodziny → 404 |
| Identyfikatory | UUID v7; **klient może nadać id** (desktop) → ponowienie żądania nie tworzy duplikatu |
| Stronicowanie | kursor po `id` (UUID v7 jest sortowalny w czasie): `?before=<id>&limit=20` |
| Czas | UTC wszędzie, `DateTime.UtcNow` za interfejsem `TimeProvider` (testowalność) |
| Pliki | `IFileStorage` → `LocalFileStorage` (katalog z konfiguracji); URL podpisany HMAC, ważny ~15 min, obsługa `Range` |
| Dokumentacja | OpenAPI (`/openapi/v1.json`) + interfejs Scalar w trybie Development |
| Testy | xUnit + `WebApplicationFactory` na osobnej bazie `guardian_test` |

---

## 2. Etap 1: API dla aplikacji desktopowej

Cel: wszystko, czego potrzebuje Guardian.Desktop, żeby zastąpić lokalne konta, rodzinę, bazę twarzy
i wysyłać incydenty. Desktop ma dwie tożsamości:

- **zalogowany administrator (JWT)** obsługuje ekrany zarządzania: rodzina, użytkownicy, twarze, zdarzenia, ustawienia;
- **stacja (klucz urządzenia)** działa w tle: wysyła incydenty, synchronizuje twarze i kamery, wysyła sygnał „żyję”.
  Działa także wtedy, gdy nikt nie jest zalogowany.

### 1.0 Fundamenty

- [ ] Globalna obsługa błędów (`ProblemDetails`), walidacja, logowanie żądań.
- [ ] `IFileStorage` + `LocalFileStorage` (`Storage:RootPath` w konfiguracji), endpoint plików z podpisanym URL.
- [ ] OpenAPI + Scalar, health check `GET /health` (sprawdza połączenie z bazą).
- [ ] Projekt testów `Guardian.API.Tests`: baza `guardian_test` (do utworzenia ręcznie w pgAdmin, właściciel `guardian`).
- [ ] Usunięcie przykładowego `WeatherForecast`.

### 1.1 Konta użytkowników

| Endpoint | Opis |
|---|---|
| `POST /auth/register` | email, hasło, imię, nazwisko; e-mail normalizowany do małych liter |
| `POST /auth/login` | → access + refresh token |
| `POST /auth/refresh` | rotacja refresh tokenu (stary unieważniony) |
| `POST /auth/logout` | unieważnia refresh token |
| `GET /me` / `PATCH /me` | profil |

Serwisy: `AuthService`, `TokenService`; repozytoria: `UserRepository`, `RefreshTokenRepository`.

### 1.2 Rodziny i członkowie (ekran „Użytkownicy” w desktopie)

| Endpoint | Uprawnienie | Opis |
|---|---|---|
| `POST /families` | User | tworzy rodzinę, twórca = `Owner` |
| `GET /families/mine` | User | rodziny użytkownika z jego rolą |
| `GET /families/{id}/members` | Member | lista członków |
| `PATCH /families/{id}/members/{userId}` | Admin | zmiana roli, powiadomienia |
| `DELETE /families/{id}/members/{userId}` | Admin / sam użytkownik | usunięcie lub opuszczenie rodziny |
| `POST /families/{id}/invitations` | Admin | kod zaproszenia (np. 8 znaków, ważny 7 dni) |
| `GET /families/{id}/invitations`, `DELETE .../{invId}` | Admin | lista, unieważnienie |
| `POST /families/join` | User | dołączenie kodem (używa też telefon) |

Reguły z desktopu przeniesione do API: nie można usunąć ani zdegradować ostatniego Ownera/Admina, nie można usunąć siebie
inaczej niż przez „opuść rodzinę”.

### 1.3 Parowanie i obsługa stacji

| Endpoint | Uprawnienie | Opis |
|---|---|---|
| `POST /families/{id}/devices` | Admin | rejestruje stację → **klucz zwracany jednorazowo** |
| `GET /families/{id}/devices`, `DELETE .../{deviceId}` | Admin | lista stacji (z `last_seen_at`), odłączenie |
| `GET /devices/me` | Device | dane stacji i rodziny |
| `PUT /devices/me/heartbeat` | Device | `app_version`, aktualizuje `last_seen_at` (co ~60 s) |
| `GET/PUT /devices/me/settings` | Device | czułość 1–5, model twarzy, model YOLO, augmentacja (jsonb) |
| `PUT /devices/me/cameras` | Device | pełna lista kamer (upsert po `local_id`, brakujące → `is_active = false`) |

Uwierzytelnianie stacji: własny `AuthenticationHandler` dla `X-Device-Key` (hash → `devices`).

### 1.4 Twarze

Desktop obsługuje dwa przypadki:
- **osoby bez konta** w rodzinie (dzieci): administrator dodaje je na ekranie „Znane twarze”;
- **przetwarzanie zdjęć** dodanych przez członków na telefonie (status `Pending`).

| Endpoint | Uprawnienie | Opis |
|---|---|---|
| `GET/POST /families/{id}/face-identities` | Member / Admin | lista profili rodziny (także członków z kontem); dodanie osoby bez konta |
| `PATCH/DELETE /families/{id}/face-identities/{identityId}` | Admin | tylko profile rodzinne (nie cudze konta) |
| `POST /devices/me/face-samples` | Device | upload zdjęcia z kamery lub pliku **razem z embeddingami** → od razu `Accepted` |
| `DELETE /devices/me/face-samples/{id}` | Device | usunięcie zdjęcia profilu rodzinnego |
| `GET /devices/me/face-sync?version=N` | Device | `304`, gdy brak zmian; inaczej profile, zdjęcia, embeddingi (SFace) i lista `Pending` do przetworzenia |
| `GET /devices/me/face-samples/{id}/file` | Device | pobranie zdjęcia do przetworzenia |
| `POST /devices/me/face-samples/{id}/result` | Device | `Accepted` + embeddingi (wariant, wektor) albo `Rejected` + powód |
| `POST /devices/me/face-samples/{id}/embeddings` | Device | dołożenie embeddingów innego modelu do już przyjętego zdjęcia |

Każda zmiana twarzy członka lub profilu rodzinnego zwiększa `families.face_data_version`
(atomowo: `UPDATE families SET face_data_version = face_data_version + 1`).

### 1.5 Incydenty

| Endpoint | Uprawnienie | Opis |
|---|---|---|
| `POST /devices/me/incidents` | Device | metadane (id nadane przez desktop → idempotentne), kamera po `local_id`, rozpoznane profile |
| `PUT /devices/me/incidents/{id}/video` | Device | upload MP4 (strumieniowo, limit rozmiaru), `stored_files.uploaded_at` po zakończeniu |
| `PUT /devices/me/incidents/{id}/thumbnail` | Device | miniatura JPG |
| `GET /incidents?familyId&status&before&limit` | Member | lista (z flagą „nieprzeczytane” dla użytkownika) |
| `GET /incidents/{id}` | Member | szczegóły + rozpoznani domownicy |
| `GET /incidents/{id}/video-url` | Member | podpisany URL (~15 min) |
| `PATCH /incidents/{id}/status` | Member | `Confirmed` / `FalseAlarm` (+ `reviewed_by`, `reviewed_at`) |
| `DELETE /incidents/{id}` | Admin | usuwa zdarzenie i pliki |

### 1.6 Kryteria ukończenia etapu 1

- [ ] Wszystkie endpointy z 1.1–1.5 mają testy integracyjne (szczęśliwa ścieżka + brak uprawnień).
- [ ] Scenariusz end-to-end w Scalar/`.http`: rejestracja → rodzina → parowanie stacji → kamery
      → incydent z nagraniem → odtworzenie nagrania przez podpisany URL.
- [ ] Członek rodziny nie widzi danych innej rodziny; stacja nie może działać na innej rodzinie.

---

## 3. Etap 2: podłączenie Guardian.Desktop do API

Zasada: **desktop działa także offline**. Lokalna baza SQLite zostaje jako cache i kolejka wysyłki
(outbox). Monitoring i nagrywanie nigdy nie czekają na sieć.

### 2.1 Klient API i pierwsze uruchomienie

- [ ] `app/api/client.py`: `ApiClient` (`httpx`), obsługa JWT + odświeżanie, nagłówek `X-Device-Key`, ponawianie z backoffem.
- [ ] Konfiguracja: `API_BASE_URL` w `settings.py`; poświadczenia stacji w `data/device.json` (poza gitem).
- [ ] Kreator pierwszego uruchomienia zamiast lokalnej rejestracji:
  1. logowanie lub rejestracja konta (API),
  2. wybór istniejącej rodziny albo utworzenie nowej,
  3. parowanie stacji → zapis klucza urządzenia,
  4. import istniejących danych lokalnych: osoby i zdjęcia twarzy, kamery, opcjonalnie stare incydenty.

### 2.2 Podmiana repozytoriów (przygotowane interfejsy z etapu desktopowego)

| Moduł desktopu | Obecnie | Po integracji |
|---|---|---|
| `AuthService` / `UserService` | SQLite `users` | `/auth/*`, `/families/{id}/members`, zaproszenia |
| `CameraService` | `camera_registry.json` | lokalny JSON + `PUT /devices/me/cameras` po każdej zmianie |
| `FaceService` | SQLite `persons`, `face_samples`, `face_embeddings` | lokalny cache + `face-sync`; nowe zdjęcia → `POST /devices/me/face-samples` |
| `IncidentService` | SQLite `incidents` | lokalny zapis + outbox → `POST /devices/me/incidents` + upload nagrania |
| `AlertService` | kolejka UI | bez zmian lokalnie; powiadomienia telefonów wysyła API (etap 3) |
| `SettingsService` | `app_settings.json` | lokalnie + `PUT /devices/me/settings` |

Zmiany w lokalnej bazie desktopu: kolumna `remote_id` w `persons` i `face_samples`, `synced` / `sync_error`
w `incidents` (pole `synced` już istnieje).

### 2.3 Usługi synchronizacji w tle (wątki obok monitoringu)

- [ ] **Outbox incydentów:** co kilka sekund wysyła niezsynchronizowane incydenty, potem nagranie i miniaturę;
      po sukcesie `synced = 1`. Id incydentu nadaje desktop (UUID v7), więc ponowienie jest bezpieczne.
- [ ] **Synchronizacja twarzy:** co ~30 s `face-sync?version=`; przy zmianach aktualizuje lokalny cache
      embeddingów; zdjęcia `Pending` przetwarza istniejącym pipeline'em (YOLO → DeepFace → warianty) i odsyła wynik.
      Po zmianie modelu twarzy dolicza embeddingi nowego modelu i wysyła je do API.
- [ ] **Heartbeat** co 60 s (+ wersja aplikacji).
- [ ] Stan połączenia na panelu głównym: „Online / Offline — X incydentów czeka na wysłanie”.

### 2.4 Kryteria ukończenia etapu 2

- [ ] Nowa instalacja desktopu przechodzi kreator i paruje się ze stacją w API.
- [ ] Incydent wykryty bez internetu zostaje wysłany po odzyskaniu połączenia (test: wyłączone API → włączone).
- [ ] Twarz dodana w desktopie trafia do API; usunięcie członka z rodziny w API → desktop przestaje go rozpoznawać.
- [ ] Testy Pythona z atrapą API (`respx`) dla klienta i outboxu.

---

## 4. Etap 3: API dla aplikacji mobilnej

Szczegółowa instrukcja etapów 3–4 (endpointy, reguły, testy, funkcjonalności aplikacji): [etap-3-4-instrukcja.md](etap-3-4-instrukcja.md).

Większość endpointów zdarzeń i rodzin powstaje w etapie 1. Dochodzi to, co dotyczy wyłącznie telefonu.

| Endpoint | Opis |
|---|---|
| `POST /families/join` | dołączenie kodem (z etapu 1) |
| `POST /incidents/{id}/read` | oznaczenie jako przeczytane (`incident_reads`) |
| `GET /incidents?unreadOnly=true` | licznik i lista nowych dla użytkownika |
| `POST /me/face/consent` | zgoda RODO; tworzy `face_identities` użytkownika |
| `GET /me/face/samples` | zdjęcia ze statusem: przetwarzanie / gotowe / odrzucone (powód) |
| `POST /me/face/samples` | upload zdjęcia → `Pending`, wzrost `face_data_version` we wszystkich rodzinach użytkownika |
| `DELETE /me/face/samples/{id}` | usunięcie (embeddingi kaskadowo) |
| `DELETE /me/face` | usunięcie wszystkich danych biometrycznych (RODO) |
| `POST /me/push-tokens`, `DELETE /me/push-tokens/{token}` | rejestracja telefonu do powiadomień |

Powiadomienia:
- [ ] `INotificationService` + implementacja FCM (Firebase Admin SDK); konto serwisowe w konfiguracji poza gitem.
- [ ] Po utworzeniu incydentu wiadomość trafia do kolejki w tle (`Channel<T>` + `BackgroundService`),
      więc odpowiedź dla desktopu nie czeka na FCM.
- [ ] Wysyłka do członków z `notifications_enabled = true`; nieważne tokeny są usuwane.

Kryteria ukończenia: telefon dostaje push w ciągu kilku sekund od zapisania incydentu; zdjęcie dodane w telefonie
po przetworzeniu przez stację jest rozpoznawane przez kamerę.

---

## 5. Etap 4: aplikacja mobilna (poza tym repozytorium API)

Ekrany: logowanie i rejestracja → dołączenie do rodziny kodem → lista zdarzeń → szczegóły z wideo
→ oznaczenie zdarzenia → „Moja twarz” (zgoda, kreator 3–5 zdjęć z kontrolą ML Kit, statusy) → ustawienia powiadomień.

---

## 6. Etap 5: dopracowanie

- [ ] Rate limiting logowania i rejestracji (`Microsoft.AspNetCore.RateLimiting`).
- [ ] `audit_logs` dla operacji administracyjnych (role, usunięcia, parowanie stacji).
- [ ] Retencja: automatyczne usuwanie nagrań starszych niż N dni (ustawienie rodziny).
- [ ] Docker Compose (API + PostgreSQL), HTTPS, wdrożenie.
- [ ] Opcjonalnie: MinIO/S3 jako drugi `IFileStorage`, SignalR zamiast pollingu `face-sync`.

---

## 7. Zmiany względem database-design.md

- `incidents.device_id` jest opcjonalne (usunięcie stacji nie kasuje historii) — już w migracji `InitialCreate`.
- Desktop nadaje id incydentów i zdjęć (UUID v7), żeby ponowienia były idempotentne.
- Do rozważenia przy etapie 1: `devices.revoked_at` (odłączenie stacji bez usuwania historii)
  oraz `families.retention_days` (etap 5).

## 8. Otwarte decyzje

| Temat | Przyjęte założenie |
|---|---|
| Przechowywanie plików | lokalny dysk serwera (`LocalFileStorage`), później ewentualnie MinIO/S3 |
| Kilka rodzin na użytkownika | tak w API; stacja należy do jednej rodziny |
| Lokalne konta w desktopie | znikają po integracji; logowanie tylko przez API, monitoring działa bez logowania |
