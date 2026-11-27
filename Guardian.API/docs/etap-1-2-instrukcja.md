# Etapy 1–2: instrukcja wykonania

Instrukcja krok po kroku dla dwóch pierwszych etapów z [api-plan.md](api-plan.md):

- **Etap 1:** API dla aplikacji desktopowej (Guardian.API, .NET 10),
- **Etap 2:** podłączenie Guardian.Desktop (Python) do API.

Schemat bazy i reguły uprawnień opisuje [database-design.md](database-design.md). Kroki wykonujemy w podanej
kolejności, bo każdy korzysta z poprzednich. Każdy krok ma sekcję **Gotowe, gdy**, czyli warunek przejścia dalej.

---

# ETAP 1: API dla aplikacji desktopowej

## Ogólne zasady (obowiązują we wszystkich krokach)

**Struktura plików** (istniejąca + jeden nowy folder `Infrastructure/`):

```text
Guardian.API/Guardian.API/
├── Controllers/        cienkie kontrolery: walidacja DTO → serwis → kod HTTP
├── Services/           logika biznesowa, sprawdzanie uprawnień, wyjątki domenowe
├── Repositories/       zapytania EF Core (bez logiki biznesowej)
├── Models/Entities|Dtos|Enums
├── Data/               DbContext, konfiguracje, migracje
└── Infrastructure/     NOWY: sprawy przekrojowe — Auth/, Errors/, Storage/, Options/
```

`Infrastructure/` mieści elementy, które nie są logiką biznesową ani dostępem do bazy (uwierzytelnianie,
obsługa błędów, magazyn plików, klasy opcji konfiguracji).

**Konwencje:**

| Temat | Wymóg |
|---|---|
| Ścieżki | wszystkie endpointy pod `/api/v1` |
| Format | JSON `camelCase`; enumy jako tekst (`"Owner"`, `"UnknownFace"`) |
| Daty | ISO 8601 w UTC (`2026-10-19T21:22:21Z`) |
| Identyfikatory | UUID; desktop może nadać własne UUID v7 (incydenty, zdjęcia), API je przyjmuje |
| Błędy | zawsze `ProblemDetails` z rozszerzeniem `code` (stały identyfikator błędu dla klienta) |
| Zasób spoza rodziny | 404 (nie zdradzamy, że istnieje); brak roli w znanej rodzinie: 403 |
| Kontrolery | nie używają `DbContext` ani repozytoriów bezpośrednio, tylko serwisów |
| Asynchroniczność | wszystkie operacje I/O `async` z `CancellationToken` |

**Kody błędów (`code`)** używane w całym API:

| HTTP | code | Kiedy |
|---|---|---|
| 400 | `validation_failed` | niepoprawne dane (plus słownik `errors` pole → komunikaty) |
| 401 | `invalid_credentials` | zły e-mail lub hasło (jeden komunikat dla obu przypadków) |
| 401 | `invalid_refresh_token` | token odświeżania nieważny, wygasły lub już użyty |
| 401 | `invalid_device_key` | klucz stacji błędny lub stacja odłączona |
| 403 | `account_disabled` | konto zablokowane |
| 403 | `insufficient_role` | użytkownik jest w rodzinie, ale ma za niską rolę |
| 404 | `not_found` | zasób nie istnieje lub jest poza zasięgiem użytkownika/stacji |
| 409 | `email_taken`, `already_member`, `last_owner`, `sample_already_processed`, `id_conflict` | konflikty opisane w krokach |
| 410 | `invitation_expired` | zaproszenie wygasło lub zostało użyte |
| 413 | `file_too_large` | przekroczony limit rozmiaru pliku |
| 415 | `unsupported_media_type` | niedozwolony typ pliku |

---

## Krok 1.0: Fundamenty

### 1.0.1 Pakiety

```powershell
dotnet add package Microsoft.AspNetCore.Authentication.JwtBearer
dotnet add package Scalar.AspNetCore
dotnet add package Microsoft.Extensions.Diagnostics.HealthChecks.EntityFrameworkCore
```

### 1.0.2 Opcje konfiguracji (`Infrastructure/Options/`)

| Klasa | Sekcja | Pola | Walidacja przy starcie |
|---|---|---|---|
| `JwtOptions` | `Jwt` | `Issuer`, `Audience`, `SigningKey`, `AccessTokenMinutes` (15), `RefreshTokenDays` (30) | `SigningKey` ≥ 32 znaki |
| `StorageOptions` | `Storage` | `RootPath` (`storage`), `SigningKey`, `UrlLifetimeMinutes` (15), `MaxVideoBytes` (200 MB), `MaxImageBytes` (5 MB) | `SigningKey` ≥ 32 znaki |

- Rejestracja: `AddOptions<T>().Bind(...).ValidateDataAnnotations().ValidateOnStart()`, więc aplikacja nie wystartuje z błędną konfiguracją.
- Sekrety (`Jwt:SigningKey`, `Storage:SigningKey`) trafiają do `appsettings.Local.json` (poza gitem), a reszta do `appsettings.json`.
- Katalog `storage/` dopisz do `Guardian.API/.gitignore`.

### 1.0.3 Obsługa błędów (`Infrastructure/Errors/`)

- `ApiException(int status, string code, string message)` oraz klasy pochodne: `NotFoundException`,
  `ForbiddenException`, `ConflictException(code)`, `GoneException(code)`, `ValidationException(errors)`.
- `ApiExceptionHandler : IExceptionHandler` zamienia `ApiException` na `ProblemDetails` z `code`, a każdy inny
  wyjątek na 500 bez szczegółów (szczegóły tylko w logu).
- Walidacja DTO: atrybuty DataAnnotations + `[ApiController]`. Odpowiedź 400 jest dostosowana tak, żeby też zawierała `code = validation_failed`.
- `builder.Services.AddProblemDetails()` + `app.UseExceptionHandler()`.

### 1.0.4 Magazyn plików (`Infrastructure/Storage/`)

```csharp
public interface IFileStorage
{
    Task<StoredFile> SaveAsync(string objectKey, Stream content, string contentType, long maxBytes, CancellationToken ct);
    Task<Stream> OpenReadAsync(StoredFile file, CancellationToken ct);
    Task DeleteAsync(StoredFile file, CancellationToken ct);
}
```

Wymagania dla `LocalFileStorage`:
- Zapisuje do `{RootPath}/{objectKey}`, najpierw do pliku tymczasowego `*.part`, potem zmienia nazwę. Przerwany upload nie zostawia uszkodzonego pliku.
- W trakcie zapisu liczy `SizeBytes` i `Sha256`. Po przekroczeniu `maxBytes` przerywa zapis i rzuca 413 `file_too_large`.
- `objectKey` nie może zawierać `..` ani ścieżek bezwzględnych (ochrona przed path traversal).
- Klucze plików:
  - `families/{familyId}/incidents/{incidentId}/video.mp4`
  - `families/{familyId}/incidents/{incidentId}/thumbnail.jpg`
  - `faces/{identityId}/{sampleId}.jpg`

**Podpisane URL-e:** `FileUrlSigner` (HMAC-SHA256 z `Storage:SigningKey`).

| Endpoint | Uwierzytelnianie | Opis |
|---|---|---|
| `GET /api/v1/files/{fileId}?exp={unix}&sig={hmac}` | anonimowy (podpis zastępuje logowanie) | zwraca plik |

- Podpis liczony z `"{fileId}:{exp}"`; porównanie w stałym czasie (`CryptographicOperations.FixedTimeEquals`).
- Wygasły albo błędny podpis → 404 (nie zdradzamy powodu).
- Odpowiedź przez `Results.File(stream, contentType, enableRangeProcessing: true)`, więc odtwarzacz może przewijać wideo (`Range`).
- Nagłówki: `Cache-Control: private, max-age=<czas do wygaśnięcia>`.

### 1.0.5 OpenAPI, Scalar, health check

- `AddOpenApi()` z opisem schematów zabezpieczeń `Bearer` (JWT) i `DeviceKey` (nagłówek `X-Device-Key`).
- W trybie Development: `app.MapOpenApi()` i `app.MapScalarApiReference()` (UI pod `/scalar/v1`).
- `GET /health` (anonimowy) sprawdza połączenie z bazą (`AddDbContextCheck<GuardianDbContext>()`).
  Desktop używa go w kreatorze do sprawdzenia adresu serwera.
- Usuń `WeatherForecast.cs` i `WeatherForecastController.cs`, a `Guardian.API.http` przepisz na przykłady nowych endpointów.

### 1.0.6 Zmiany w bazie (migracja `Stage1Changes`)

| Zmiana | Po co |
|---|---|
| `devices.revoked_at` (timestamptz, null) | odłączenie stacji bez usuwania historii zdarzeń |
| `face_identities.consent_given_by_id` (FK users, SetNull) | kto zarejestrował zgodę: sam użytkownik albo administrator w imieniu osoby bez konta lub domownika |

### 1.0.7 Projekt testów

- `Guardian.API.Tests` (xUnit), dodany do `Guardian.API.slnx`.
- Pakiety: `Microsoft.AspNetCore.Mvc.Testing`, `Respawn`, `FluentAssertions` (opcjonalnie).
- Baza `guardian_test`, właściciel `guardian`. **Utwórz ją ręcznie w pgAdmin**, bo rola nie ma uprawnienia CREATEDB.
- `ApiFactory : WebApplicationFactory<Program>` podmienia connection string na `guardian_test` i katalog storage na tymczasowy.
- Raz na start: `Database.MigrateAsync()`. Przed każdym testem `Respawn` czyści tabele.
- Pomocnicze metody: `RegisterAndLoginAsync()`, `CreateFamilyAsync()`, `PairDeviceAsync()` zwracające klienta HTTP z ustawionym tokenem lub kluczem.

**Gotowe, gdy:** aplikacja startuje, `/health` zwraca `Healthy`, Scalar pokazuje dokumentację, test `GET /health`
przechodzi, a błędna konfiguracja (brak `SigningKey`) blokuje start z czytelnym komunikatem.

---

## Krok 1.1: Konta użytkowników i JWT

### Elementy

| Warstwa | Elementy |
|---|---|
| Infrastructure/Auth | `TokenService` (generowanie JWT i refresh tokenów), konfiguracja `AddAuthentication().AddJwtBearer()` |
| Services | `AuthService`, `UserService` |
| Repositories | `UserRepository`, `RefreshTokenRepository` |
| Dtos | `RegisterRequest`, `LoginRequest`, `RefreshRequest`, `AuthResponse`, `UserDto`, `MeResponse`, `UpdateMeRequest`, `ChangePasswordRequest` |
| Controllers | `AuthController`, `MeController` |

### Reguły

- E-mail normalizowany: `Trim().ToLowerInvariant()`, maks. 256 znaków, format e-mail.
- Hasło: min. 8 znaków. Hash przez `PasswordHasher<User>` (PBKDF2, sól, wersjonowanie formatu).
- Imię i nazwisko: 1–100 znaków po `Trim()`.
- **Access token (JWT, HS256):** ważny 15 min; claimy `sub` (userId), `email`, `jti`. Bez ról, bo rola zależy od rodziny i jest sprawdzana w serwisie.
- **Refresh token:** 64 losowe bajty (base64url), ważny 30 dni. W bazie tylko SHA-256 (`token_hash`).
- **Rotacja:** każde odświeżenie unieważnia stary token (`revoked_at`) i wydaje nowy.
- **Wykrycie ponownego użycia:** użycie już unieważnionego tokenu unieważnia **wszystkie** tokeny użytkownika (ktoś mógł go wykraść).
- Zablokowane konto (`is_active = false`) nie zaloguje się ani nie odświeży tokenu.

### Endpointy

| Metoda i ścieżka | Auth | Żądanie | Odpowiedź | Cel i wymagania |
|---|---|---|---|---|
| `POST /auth/register` | — | `{email, password, firstName, lastName}` | 201 `AuthResponse` | Zakłada konto i od razu loguje. 409 `email_taken`. |
| `POST /auth/login` | — | `{email, password}` | 200 `AuthResponse` | 401 `invalid_credentials` (ten sam komunikat dla złego e-maila i hasła), 403 `account_disabled`. Ustawia `last_login_at`. |
| `POST /auth/refresh` | — | `{refreshToken}` | 200 `AuthResponse` | Rotacja tokenu. 401 `invalid_refresh_token`. |
| `POST /auth/logout` | — | `{refreshToken}` | 204 | Unieważnia token; nieznany token też daje 204 (idempotentnie). |
| `GET /me` | JWT | — | 200 `MeResponse` | Profil + lista rodzin z rolami. Desktop sprawdza tu rolę w rodzinie stacji. |
| `PATCH /me` | JWT | `{firstName?, lastName?}` | 200 `UserDto` | |
| `POST /me/password` | JWT | `{currentPassword, newPassword}` | 204 | 400 przy błędnym obecnym haśle; unieważnia wszystkie refresh tokeny. |

```jsonc
// AuthResponse
{
  "accessToken": "eyJ...", "accessTokenExpiresAt": "2026-10-19T21:37:00Z",
  "refreshToken": "q3Zk...", "refreshTokenExpiresAt": "2026-11-18T21:22:00Z",
  "user": { "id": "...", "email": "dawid@example.com", "firstName": "Dawid", "lastName": "M." }
}
// MeResponse
{ "id": "...", "email": "...", "firstName": "...", "lastName": "...",
  "families": [ { "id": "...", "name": "Dom", "role": "Owner" } ] }
```

**Testy:** rejestracja i login; duplikat e-maila (także inną wielkością liter); złe hasło; rotacja (stary refresh
po użyciu daje 401); ponowne użycie unieważnionego tokenu unieważnia wszystkie; zablokowane konto; `/me` bez tokenu daje 401.

**Gotowe, gdy:** w Scalar da się zarejestrować, zalogować, odświeżyć token i pobrać `/me`, a testy przechodzą.

---

## Krok 1.2: Rodziny, członkowie, zaproszenia

### Elementy

| Warstwa | Elementy |
|---|---|
| Services | `FamilyAccessService` (wspólne sprawdzanie członkostwa), `FamilyService`, `MemberService`, `InvitationService` |
| Repositories | `FamilyRepository`, `FamilyMemberRepository`, `InvitationRepository` |
| Controllers | `FamiliesController`, `MembersController`, `InvitationsController` |

**`FamilyAccessService`** to centralny punkt uprawnień, używany przez wszystkie kolejne kroki:

```csharp
Task<FamilyMember> RequireMemberAsync(Guid familyId, Guid userId, FamilyRole minRole = FamilyRole.Member, CancellationToken ct = default);
// brak członkostwa → NotFoundException; za niska rola → ForbiddenException("insufficient_role")
// hierarchia ról: Owner > Admin > Member
Task BumpFaceDataVersionAsync(Guid familyId, CancellationToken ct);  // atomowe UPDATE ... SET face_data_version = face_data_version + 1
```

### Reguły ról

- Twórca rodziny zostaje `Owner`. W rodzinie musi zawsze być co najmniej jeden `Owner` (inaczej 409 `last_owner`).
- `Admin` zarządza członkami z rolą `Member` i `Admin`. Nadać lub odebrać rolę `Owner` może tylko `Owner`.
- `Admin` nie może usunąć ani zmienić `Ownera`.
- Każda zmiana składu rodziny (dołączenie, usunięcie, opuszczenie) wywołuje `BumpFaceDataVersionAsync`, bo zmienia zbiór rozpoznawanych twarzy.

### Endpointy: rodziny

| Metoda i ścieżka | Rola | Żądanie | Odpowiedź | Cel i wymagania |
|---|---|---|---|---|
| `POST /families` | zalogowany | `{name}` (1–100) | 201 `FamilyDto` | tworzy rodzinę, twórca = Owner |
| `GET /families/mine` | zalogowany | — | 200 `FamilyDto[]` | rodziny użytkownika z jego rolą |
| `GET /families/{id}` | Member | — | 200 `FamilyDetailsDto` | nazwa, rola, liczba członków i stacji |
| `PATCH /families/{id}` | Admin | `{name}` | 200 `FamilyDto` | zmiana nazwy |
| `DELETE /families/{id}` | Owner | — | 204 | usuwa rodzinę i **pliki** jej incydentów oraz profili rodzinnych z magazynu |

### Endpointy: członkowie

| Metoda i ścieżka | Rola | Żądanie | Odpowiedź | Cel i wymagania |
|---|---|---|---|---|
| `GET /families/{id}/members` | Member | — | 200 `MemberDto[]` | `{userId, email, firstName, lastName, role, joinedAt, notificationsEnabled, hasFaceProfile}` |
| `POST /families/{id}/members` | Admin | `{email, firstName, lastName, password, role}` | 201 `MemberDto` | **Administrator zakłada konto domownikowi** (zastępuje dotychczasowe dodawanie użytkownika w desktopie, zanim powstanie aplikacja mobilna). Gdy e-mail już istnieje: 409 `email_taken`, wtedy należy użyć zaproszenia. |
| `PATCH /families/{id}/members/{userId}` | Admin | `{role}` | 200 `MemberDto` | reguły ról powyżej |
| `PATCH /families/{id}/members/me` | Member | `{notificationsEnabled}` | 200 `MemberDto` | własne ustawienie powiadomień |
| `DELETE /families/{id}/members/{userId}` | Admin | — | 204 | usunięcie członka (nie Ownera, chyba że robi to Owner, i nie ostatniego Ownera) |
| `DELETE /families/{id}/members/me` | Member | — | 204 | opuszczenie rodziny; ostatni Owner: 409 `last_owner` |

### Endpointy: zaproszenia

| Metoda i ścieżka | Rola | Żądanie | Odpowiedź | Cel i wymagania |
|---|---|---|---|---|
| `POST /families/{id}/invitations` | Admin | `{role, email?, expiresInDays?}` (1–30, domyślnie 7) | 201 `{id, code, role, email, expiresAt}` | Kod 8 znaków z alfabetu bez znaków mylących (`ABCDEFGHJKLMNPQRSTUVWXYZ23456789`), unikalny. Rola `Owner` niedozwolona. |
| `GET /families/{id}/invitations` | Admin | — | 200 `InvitationDto[]` | tylko aktywne (niewykorzystane i niewygasłe) |
| `DELETE /families/{id}/invitations/{invitationId}` | Admin | — | 204 | unieważnienie |
| `POST /families/join` | zalogowany | `{code}` | 200 `FamilyDto` | Kod jednorazowy. Nieznany kod: 404; wygasły lub użyty: 410 `invitation_expired`; już członek: 409 `already_member`; zaproszenie na inny e-mail: 404. |

**Testy:** pełne macierze uprawnień (Member, Admin, Owner, obcy użytkownik) dla każdego endpointu; ostatni Owner;
jednorazowość kodu; wygaśnięcie (z `FakeTimeProvider`); wzrost `face_data_version` po dołączeniu lub usunięciu.

**Gotowe, gdy:** da się odtworzyć dzisiejszy ekran „Użytkownicy” z desktopu (lista, dodanie konta, zmiana roli,
blokada, usunięcie) samymi wywołaniami API, a obcy użytkownik dostaje 404 na każdy zasób rodziny.

> Blokowanie kont z desktopu (`is_active`) dotyczyło lokalnej bazy. W API odpowiednikiem jest usunięcie z rodziny.
> Blokada całego konta pozostaje funkcją administracyjną serwera, nie rodziny.

---

## Krok 1.3: Parowanie i obsługa stacji

### Elementy

| Warstwa | Elementy |
|---|---|
| Infrastructure/Auth | `DeviceKeyAuthenticationHandler` (schemat `DeviceKey`), polityka `Device` |
| Services | `DeviceService`, `CameraService` |
| Repositories | `DeviceRepository`, `CameraRepository` |
| Controllers | `FamilyDevicesController` (zarządzanie przez admina), `DeviceSelfController` (`/devices/me/*`) |

### Klucz stacji

- Format: `gdk_` + 32 losowe bajty base64url. Zwracany **tylko raz**, przy parowaniu.
- W bazie: SHA-256 (hex) w `devices.api_key_hash` (unikalny indeks).
- `DeviceKeyAuthenticationHandler` czyta nagłówek `X-Device-Key`, liczy hash, szuka stacji z `revoked_at IS NULL`
  i ustawia claimy `device_id` oraz `family_id`. Brak lub zły klucz daje 401 `invalid_device_key`.
- Endpointy `/devices/me/*` wymagają polityki `Device`. Użytkownik z JWT dostaje do nich 401, a stacja do endpointów użytkownika też 401.
- Stacja widzi wyłącznie swoją rodzinę: każdy serwis stacji filtruje po `family_id` z claimu.

### Endpointy: zarządzanie stacjami (administrator, JWT)

| Metoda i ścieżka | Rola | Żądanie | Odpowiedź | Cel i wymagania |
|---|---|---|---|---|
| `POST /families/{id}/devices` | Admin | `{name}` (1–100) | 201 `{deviceId, familyId, name, apiKey}` | parowanie; `apiKey` jest pokazywany tylko w tej odpowiedzi |
| `GET /families/{id}/devices` | Admin | — | 200 `DeviceDto[]` | `{id, name, lastSeenAt, appVersion, revokedAt, isOnline}`; `isOnline` = heartbeat w ostatnich 3 min |
| `PATCH /families/{id}/devices/{deviceId}` | Admin | `{name}` | 200 `DeviceDto` | zmiana nazwy |
| `DELETE /families/{id}/devices/{deviceId}` | Admin | — | 204 | **odłączenie** (`revoked_at = now`); klucz przestaje działać, historia zdarzeń zostaje |
| `POST /families/{id}/devices/{deviceId}/rotate-key` | Admin | — | 200 `{apiKey}` | nowy klucz, stary od razu nieważny (np. po kradzieży komputera) |

### Endpointy: stacja (klucz urządzenia)

| Metoda i ścieżka | Żądanie | Odpowiedź | Cel i wymagania |
|---|---|---|---|
| `GET /devices/me` | — | 200 `{deviceId, name, family: {id, name}, faceDataVersion}` | desktop sprawdza po starcie, czy klucz działa |
| `PUT /devices/me/heartbeat` | `{appVersion}` (maks. 32) | 204 | sygnał „żyję” co 60 s; ustawia `last_seen_at`, `app_version` |
| `GET /devices/me/settings` | — | 200 `DeviceSettingsDto` | ustawienia AI stacji (`null`, jeśli nigdy nie wysłano) |
| `PUT /devices/me/settings` | `DeviceSettingsDto` | 200 `DeviceSettingsDto` | zapis w `devices.settings` (jsonb) |
| `PUT /devices/me/cameras` | `{cameras: [{localId, name}]}` (maks. 32) | 200 `CameraDto[]` | **pełna lista kamer stacji**: upsert po `localId`, brakujące → `is_active = false` (nie usuwamy, bo zdarzenia się do nich odnoszą) |

```jsonc
// DeviceSettingsDto: walidacja: sensitivity 1–5, faceModel/yoloModel 1–64 znaki
{ "sensitivity": 3, "faceModel": "Facenet512", "yoloModel": "best.pt", "augmentation": true }
```

**Testy:** parowanie zwraca klucz, który działa; odłączona stacja dostaje 401; rotacja unieważnia stary klucz;
stacja nie widzi innej rodziny; synchronizacja kamer dezaktywuje brakujące; Member nie może sparować stacji (403).

**Gotowe, gdy:** w Scalar da się sparować stację, wysłać heartbeat, ustawienia i listę kamer kluczem urządzenia.

---

## Krok 1.4: Twarze

### Elementy

| Warstwa | Elementy |
|---|---|
| Services | `FaceIdentityService` (profile), `FaceSampleService` (zdjęcia, embeddingi), `FaceSyncService` (migawka dla stacji) |
| Repositories | `FaceIdentityRepository`, `FaceSampleRepository`, `FaceEmbeddingRepository` |
| Controllers | `FaceIdentitiesController` (admin), `DeviceFacesController` (`/devices/me/face-*`) |

### Zasięg twarzy rodziny („scope”)

Profile rozpoznawane przez rodzinę to:
- profile **rodzinne** (`face_identities.family_id = rodzina`), czyli osoby bez konta;
- profile **użytkowników**, którzy są członkami tej rodziny.

Każda operacja stacji lub administratora na profilu lub zdjęciu sprawdza, czy profil jest w zasięgu rodziny. Jeśli nie, zwraca 404.

### Walidacja embeddingów (wspólna)

- System używa jednego modelu twarzy: **SFace** (`EmbeddingValidator.Model`), więc żądania nie mają pola `model`.
- `variant`: 1–32 znaki; maks. 10 wariantów w jednym żądaniu.
- Wektor: dokładnie 128 elementów (`EmbeddingValidator.Dimension`), wszystkie skończone (bez `NaN` i `Infinity`).
- Zapis jako upsert po `(sample_id, variant)`, więc ponowienie żądania jest bezpieczne.

### Endpointy: profile (administrator, JWT)

| Metoda i ścieżka | Rola | Żądanie | Odpowiedź | Cel i wymagania |
|---|---|---|---|---|
| `GET /families/{id}/face-identities` | Member | — | 200 `FaceIdentityDto[]` | `{id, kind: "User"/"Family", userId?, displayName, samplesCount, acceptedCount, pendingCount, consentAt}` dla całego zasięgu |
| `POST /families/{id}/face-identities` | Admin | `{displayName}` **albo** `{userId}` | 201 `FaceIdentityDto` | Osoba bez konta: profil rodzinny. Członek rodziny: tworzy profil użytkownika, jeśli go nie ma (zgoda rejestrowana przez admina, `consent_given_by_id`); jeśli istnieje, zwraca 200 z istniejącym. `userId` spoza rodziny: 404. |
| `PATCH /families/{id}/face-identities/{identityId}` | Admin | `{displayName}` | 200 | tylko profile rodzinne; profil użytkownika: 403 `insufficient_role` |
| `DELETE /families/{id}/face-identities/{identityId}` | Admin | — | 204 | tylko profile rodzinne; usuwa też pliki zdjęć z magazynu |

Każda zmiana wywołuje `BumpFaceDataVersionAsync`.

### Endpointy: stacja (klucz urządzenia)

| Metoda i ścieżka | Żądanie | Odpowiedź | Cel i wymagania |
|---|---|---|---|
| `POST /devices/me/face-samples` | multipart: `file` (JPEG/PNG ≤ 5 MB) + `metadata` (JSON) | 201 `FaceSampleDto` | Zdjęcie wykonane lub wczytane w desktopie, **od razu z embeddingami**, więc status `Accepted`. Idempotentne po `id` (ponowienie z tym samym id: 200). |
| `DELETE /devices/me/face-samples/{sampleId}` | — | 204 | usunięcie zdjęcia z profilu w zasięgu rodziny (plik też) |
| `GET /devices/me/face-sync?version={n}` | — | 200 `FaceSyncDto` / 304 | migawka bazy twarzy rodziny (opis niżej) |
| `GET /devices/me/face-samples/{sampleId}/file` | — | 200 (obraz) | pobranie zdjęcia do przetworzenia (`Pending`) lub przeliczenia innym modelem |
| `POST /devices/me/face-samples/{sampleId}/result` | `{status, rejectionReason?, embeddings?}` | 200 `FaceSampleDto` | wynik przetwarzania zdjęcia `Pending` (opis niżej) |
| `PUT /devices/me/face-samples/{sampleId}/embeddings` | `{embeddings: [{variant, vector}]}` | 204 | brakujące embeddingi przyjętego zdjęcia (`needsEmbeddings`, np. po migracji na SFace) |

```jsonc
// metadata w POST /devices/me/face-samples
{ "id": "0192...(UUID v7 z desktopu)", "identityId": "...",
  "embeddings": [ { "variant": "original", "vector": [0.01, ...] }, { "variant": "low_res", "vector": [...] } ] }
```

**`face-sync`**: najważniejszy endpoint synchronizacji.

- `version` równe aktualnemu `families.face_data_version`: **304 Not Modified** (tanie odpytywanie co 30 s).
- W przeciwnym razie 200 z **pełną migawką** (danych jest mało: kilka osób × kilka zdjęć × 7 wariantów):

```jsonc
{
  "version": 14,
  "identities": [
    { "id": "...", "kind": "User", "userId": "...", "displayName": "Dawid",
      "samples": [
        { "id": "...", "status": "Accepted", "createdAt": "...",
          "embeddings": [ { "variant": "original", "vector": [...] } ],  // wektory SFace (128 elementów)
          "needsEmbeddings": false },                                   // true: Accepted, ale brak wektorów
        { "id": "...", "status": "Pending", "embeddings": [], "needsEmbeddings": true }
      ] }
  ]
}
```

- Zdjęcia `Rejected` nie są wysyłane.
- Desktop zastępuje lokalny cache tą migawką. Zdjęcia `Pending` przetwarza i wysyła `result`, a dla `needsEmbeddings` wysyła `embeddings`.

**`result`:**
- `status = Accepted` wymaga `embeddings` (co najmniej wariant `original`); `Rejected` wymaga `rejectionReason` (1–256 znaków).
- Dozwolone tylko dla zdjęcia w statusie `Pending`. Już przetworzone: 409 `sample_already_processed` (desktop traktuje to jako sukces).
- Ustawia `processed_at`, `processed_by_device_id` i wywołuje `BumpFaceDataVersionAsync`.

**Testy:** zasięg (stacja nie widzi profilu użytkownika spoza rodziny); 304 przy niezmienionej wersji; po dodaniu zdjęcia
wersja rośnie i migawka je zawiera; `result` dwa razy daje 409; walidacja wektorów (NaN, długość inna niż 128); zdjęcie
bez wektorów ma `needsEmbeddings` (np. po migracji `SingleFaceModel`); usunięcie członka z rodziny usuwa jego profil z migawki.

**Gotowe, gdy:** kluczem stacji da się dodać zdjęcie z embeddingami, pobrać migawkę i dostać 304 przy braku zmian.

---

## Krok 1.5: Incydenty

### Elementy

| Warstwa | Elementy |
|---|---|
| Services | `IncidentService`, `IIncidentNotifier` (w etapie 1 implementacja pusta, w etapie 3 wysyłka push) |
| Repositories | `IncidentRepository` |
| Controllers | `DeviceIncidentsController` (`/devices/me/incidents`), `IncidentsController` (`/incidents`) |

### Endpointy: stacja (klucz urządzenia)

| Metoda i ścieżka | Żądanie | Odpowiedź | Cel i wymagania |
|---|---|---|---|
| `POST /devices/me/incidents` | `CreateIncidentRequest` | 201 `IncidentDto` / 200 | Zapis incydentu. **Idempotentny po `id`**: istniejący incydent tej stacji daje 200 z danymi; ten sam `id` z innej stacji daje 409 `id_conflict`. Po utworzeniu wywołuje `IIncidentNotifier`. |
| `PUT /devices/me/incidents/{id}/video` | surowe body, `Content-Type: video/mp4`, ≤ 200 MB | 204 | Upload strumieniowy (bez buforowania w pamięci), nadpisuje poprzednią próbę. Ustawia `video_file_id` i `stored_files.uploaded_at`. |
| `PUT /devices/me/incidents/{id}/thumbnail` | surowe body, `image/jpeg`, ≤ 2 MB | 204 | miniatura |

```jsonc
// CreateIncidentRequest
{ "id": "0192...(UUID v7 nadany przez desktop)", "cameraLocalId": "cam-1",
  "reason": "UnknownFace", "startedAt": "...", "endedAt": "...", "personsCount": 1,
  "recognizedIdentityIds": ["..."] }
```

Walidacja: `endedAt ≥ startedAt`; `startedAt` nie później niż 5 min w przyszłość (różnice zegarów); `personsCount` 0–50;
`cameraLocalId` musi należeć do stacji (nieznana kamera: `camera_id = null`, bez błędu); identyfikatory profili
spoza zasięgu rodziny są pomijane i logowane.

Limit rozmiaru wymaga `[RequestSizeLimit]` na endpoincie wideo (Kestrel domyślnie ma ~30 MB).

### Endpointy: użytkownik (JWT)

| Metoda i ścieżka | Rola | Żądanie | Odpowiedź | Cel i wymagania |
|---|---|---|---|---|
| `GET /incidents?familyId&status&before&limit` | Member | — | 200 `{items: IncidentListItemDto[], nextCursor}` | Bez `familyId`: wszystkie rodziny użytkownika. `limit` 1–100 (domyślnie 20); `before` = id ostatniego elementu (UUID v7 rośnie w czasie). Sortowanie malejąco. |
| `GET /incidents/{id}` | Member | — | 200 `IncidentDetailsDto` | szczegóły + rozpoznani domownicy + kto i kiedy oznaczył |
| `GET /incidents/{id}/video-url` | Member | — | 200 `{url, expiresAt}` | podpisany URL ~15 min; brak wgranego nagrania: 404 |
| `PATCH /incidents/{id}/status` | Member | `{status, note?}` (note ≤ 1000) | 200 `IncidentDetailsDto` | `Confirmed` / `FalseAlarm` / `New`; ustawia `reviewed_by`, `reviewed_at` |
| `DELETE /incidents/{id}` | Admin | — | 204 | usuwa incydent i pliki z magazynu |

```jsonc
// IncidentListItemDto
{ "id": "...", "familyId": "...", "deviceName": "Komputer salon", "cameraName": "Wejście",
  "reason": "UnknownFace", "status": "New", "startedAt": "...", "durationSeconds": 12,
  "personsCount": 1, "hasVideo": true, "thumbnailUrl": "https://.../files/...?exp=..&sig=.." }
```

Pole „nieprzeczytane” (`isRead`) dochodzi w etapie 3 razem z `incident_reads`.

**Testy:** idempotencja POST (dwa razy ten sam id: jeden rekord); konflikt id między stacjami; upload wideo powyżej limitu
daje 413; zły `Content-Type` daje 415; podpisany URL działa i wygasa; Range zwraca 206; Member innej rodziny dostaje 404;
Member nie usunie incydentu (403); stronicowanie zwraca kolejne strony bez powtórzeń.

**Gotowe, gdy:** scenariusz z pliku `.http` przechodzi w całości: rejestracja → rodzina → parowanie → kamery → incydent
→ wideo → `video-url` → odtworzenie w przeglądarce z przewijaniem → oznaczenie jako fałszywy alarm.

---

## Krok 1.6: Zamknięcie etapu 1

- [x] Wszystkie testy integracyjne przechodzą (65 testów, `Guardian.API.Tests`).
- [x] Plik `Guardian.API.http` zawiera kompletny scenariusz end-to-end.
- [x] Dokumentacja OpenAPI ma opisy endpointów (komentarze XML w kontrolerach, schematy `Bearer` i `DeviceKey`).
- [x] `database-design.md` zaktualizowany o zmiany z migracji `Stage1Changes`.

**Odstępstwa od instrukcji wprowadzone przy implementacji:**
- `StorageOptions.MaxThumbnailBytes` (2 MB) — osobny limit dla miniatury incydentu.
- `PUT /devices/me/face-samples/{id}/embeddings` dla zdjęcia innego niż `Accepted` zwraca 409 `sample_not_accepted`.
- Każda odpowiedź 400 (także automatyczna walidacja DTO) ma `code = validation_failed`.
- Repozytoria i serwisy są pogrupowane w pliki według obszaru (np. `FamilyRepositories.cs`), jak konfiguracje encji.

---

# ETAP 2: podłączenie Guardian.Desktop do API

## Zasady integracji

1. **Desktop działa offline.** Monitoring, nagrywanie i rozpoznawanie twarzy nigdy nie czekają na sieć.
   Lokalna baza SQLite zostaje jako **cache** (twarze do rozpoznawania, kamery) i **kolejka wysyłki** (incydenty, zmiany).
2. **Dwie tożsamości desktopu:**
   - **klucz stacji** (stały, zapisany lokalnie): wątki w tle (incydenty, twarze, heartbeat, kamery, ustawienia);
   - **sesja administratora** (JWT, tylko w pamięci): ekrany zarządzania (członkowie, profile twarzy, zmiana statusu zdarzeń).
3. **Dostęp do ekranów:** wymaga zalogowania kontem z API. Członek z rolą `Member` ma podgląd, a `Admin`/`Owner` może zmieniać.
   Monitoring działa bez zalogowania, od uruchomienia aplikacji.
4. **Źródło prawdy:** dla kont, rodzin i profili twarzy jest nim API; dla ustawień AI i listy kamer — desktop (wysyła je do API).

## Krok 2.0: Klient API (`app/api/`)

### Pliki

| Plik | Zawartość |
|---|---|
| `app/api/client.py` | `ApiClient`: `httpx.Client`, base URL, timeouty (5 s połączenie, 60 s upload), metody per endpoint |
| `app/api/errors.py` | `ApiError(status, code, message)`, `ApiUnavailable` (brak połączenia lub 5xx), `DeviceRevoked` (401 na kluczu stacji) |
| `app/api/session.py` | `UserSession`: access i refresh token w pamięci, automatyczne `refresh` przy 401, wylogowanie |
| `app/api/credentials.py` | `DeviceCredentials` (deviceId, familyId, apiKey): zapis przez `keyring` (Menedżer poświadczeń Windows), awaryjnie plik `data/device.json` |
| `app/api/dto.py` | dataclassy odpowiedzi (Member, FaceSync, Incident...) + mapowanie z JSON |
| `app/utils/ids.py` | `uuid7()`: Python 3.11 nie ma UUID v7, więc własna implementacja zgodna z RFC 9562 |

### Wymagania

- Każda metoda zwraca DTO albo rzuca `ApiError`/`ApiUnavailable`. Widoki nigdy nie dostają surowego `httpx`.
- Ponawianie (tylko dla operacji idempotentnych): `ApiUnavailable` daje backoff 2 s → 4 s → … maks. 5 min. Odpowiedź 4xx nie jest ponawiana.
- Klient jest bezpieczny wątkowo (osobny `httpx.Client` dla wątków tła i dla UI).
- Konfiguracja: `API_BASE_URL` w `app/config/settings.py` (domyślnie `https://localhost:7xxx/api/v1`, port z `launchSettings.json`);
  w środowisku deweloperskim opcja zaufania certyfikatowi deweloperskiemu .NET.
- Zależności: `httpx`, `keyring`; w testach `respx`.

**Gotowe, gdy:** testy z `respx` pokrywają: login + odświeżenie tokenu przy 401, `DeviceRevoked`, `ApiUnavailable` przy braku serwera, poprawny `uuid7()` (sortowalny, wersja 7).

## Krok 2.1: Kreator pierwszego uruchomienia

Zastępuje obecny ekran „Konto administratora”. Uruchamia się, gdy nie ma `DeviceCredentials`.

| Ekran | Działanie | Wywołania API |
|---|---|---|
| 1. Serwer | adres API, przycisk „Sprawdź” | `GET /health` |
| 2. Konto | logowanie albo rejestracja | `POST /auth/login` / `POST /auth/register` |
| 3. Rodzina | wybór rodziny (tylko te z rolą Admin/Owner) albo utworzenie nowej | `GET /me`, `POST /families` |
| 4. Stacja | nazwa komputera (domyślnie nazwa hosta), parowanie | `POST /families/{id}/devices` → zapis klucza |
| 5. Import | przeniesienie danych lokalnych (opis niżej), pasek postępu | krok 2.2 |
| 6. Gotowe | uruchomienie monitoringu i synchronizacji | `PUT /devices/me/cameras`, `PUT /devices/me/settings` |

**Import danych lokalnych** (jednorazowo, przy pierwszym parowaniu):
- Osoby z „Znanych twarzy”: dla każdej administrator wybiera „członek rodziny (konto)” albo „osoba bez konta”
  → `POST /families/{id}/face-identities`; zapis `persons.remote_id`.
- Zdjęcia twarzy z embeddingami → `POST /devices/me/face-samples` (z istniejącymi wektorami, bez ponownego liczenia).
- Lokalne konta użytkowników **nie są przenoszone** (hasła nie mogą trafić do API). Administrator zakłada je w kroku 2.4 albo wysyła zaproszenia.
- Stare incydenty: opcjonalnie („wyślij historię”) przez outbox z kroku 2.3.

Po starcie z zapisanym kluczem: `GET /devices/me`. Jeśli odpowiada 401, stacja jest odłączona: komunikat
„Stacja została odłączona — sparuj ponownie” i powrót do kreatora (dane lokalne zostają).

**Gotowe, gdy:** nowa instalacja przechodzi kreator, a w API widać stację, jej kamery i zaimportowane twarze.

## Krok 2.2: Zmiany w lokalnej bazie desktopu (schemat v3)

| Tabela | Zmiana | Po co |
|---|---|---|
| `persons` | + `remote_id` (TEXT UNIQUE), `kind` (`user`/`family`), `remote_user_id` | powiązanie z `face_identities` w API |
| `face_samples` | + `remote_id` (TEXT UNIQUE), `status` (`accepted`/`pending`/`rejected`), `synced` (0/1) | zdjęcia z API (np. z telefonu) i wysyłka nowych |
| `incidents` | + `remote_id` (UUID v7), `upload_state` (`new`/`metadata`/`video`/`done`), `sync_attempts`, `last_sync_error` | wieloetapowa wysyłka; pole `synced` zostaje dla zgodności |
| `outbox` (nowa) | `id`, `kind`, `payload` (JSON), `attempts`, `next_attempt_at`, `last_error`, `created_at` | kolejka drobnych zmian: kamery, ustawienia, status incydentu, usunięcie zdjęcia |
| `users` | **usuwana** po imporcie (konta są w API) | |

Migracja w `Database._migrate()` (`PRAGMA user_version` 2 → 3), z zachowaniem istniejących danych.

## Krok 2.3: Synchronizacja w tle (`app/services/sync_service.py`)

Jeden wątek `SyncService` obok monitoringu. Pętla co 5 s; każde zadanie ma własny harmonogram:

| Zadanie | Częstotliwość | Działanie |
|---|---|---|
| **Heartbeat** | 60 s | `PUT /devices/me/heartbeat` z wersją aplikacji |
| **Wysyłka incydentów** | 5 s | dla incydentów z `upload_state != done`: metadane → wideo → miniatura; każdy etap idempotentny, stan zapisywany po sukcesie |
| **Outbox** | 5 s | kolejne wpisy: `cameras`, `settings`, `incident_status`, `face_sample_delete`; backoff przy błędzie |
| **Synchronizacja twarzy** | 30 s | `GET face-sync?version=`; przy 200 aktualizacja cache i przetwarzanie `Pending` / `needsEmbeddings` |

### Wymagania: wysyłka incydentów

- Incydent jest zawsze najpierw zapisywany lokalnie (jak teraz), z `remote_id = uuid7()` i `upload_state = new`.
- Po `POST /devices/me/incidents` (201 lub 200): `upload_state = metadata`. Po wgraniu wideo: `video`. Po miniaturze: `done`.
- Błąd 4xx (np. 400) zapisuje `last_sync_error` i odracza próbę o 1 h (nie zapętla się); błąd sieci uruchamia backoff.
- Lokalny plik nagrania zostaje po wysłaniu. Czyszczenie starych nagrań to osobna opcja (np. „usuwaj lokalnie po 30 dniach”).
- Status wysyłki widoczny w „Zdarzeniach” (ikona: wysłane / czeka / błąd).

### Wymagania: synchronizacja twarzy

- Migawka z API zastępuje lokalne profile i zdjęcia z `remote_id`. Elementy usunięte w API są usuwane lokalnie.
  Zdjęcia jeszcze niewysłane (`synced = 0`) zostają.
- Embeddingi z migawki trafiają do lokalnej tabeli `face_embeddings`, więc **rozpoznawanie dalej działa na lokalnym cache**
  (szybko i offline). Po zmianie cache `FaceService.invalidate_cache()`.
- Zdjęcia `Pending`: pobranie pliku → istniejący pipeline (YOLO → wycięcie głowy → DeepFace → warianty) →
  `POST .../result` z `Accepted` + embeddingi albo `Rejected` + powód (np. „Nie wykryto twarzy”). 409 traktujemy jako sukces.
- `needsEmbeddings` (po zmianie modelu na tej lub innej stacji): przeliczenie i `PUT .../embeddings`.
- Przetwarzanie zdjęć używa wspólnej blokady inferencji (jak monitoring), więc nie zakłóca analizy kamer.

### Status połączenia

`SyncService` udostępnia stan dla UI: `online`, `offline` (z liczbą oczekujących incydentów), `device_revoked`.
Panel główny pokazuje go obok stanu monitoringu.

**Gotowe, gdy:** incydent wykryty przy wyłączonym API zostaje wysłany po jego włączeniu; zdjęcie dodane w API
(np. przez Scalar jako `Pending`) zostaje przetworzone przez desktop i rozpoznawane przez kamerę.

## Krok 2.4: Podmiana repozytoriów i serwisów

Interfejsy z etapu desktopowego zostają; zmienia się implementacja i `bootstrap.py`.

| Komponent | Nowa implementacja | Zachowanie |
|---|---|---|
| `AuthService` | `ApiAuthService` | login przez `POST /auth/login`; rola = rola w rodzinie stacji z `GET /me`; konto bez członkostwa w tej rodzinie nie ma dostępu |
| `UserService` | `ApiUserService` | lista członków, `POST /families/{id}/members` (konto zakładane przez admina), zmiana roli, usunięcie, zaproszenia (nowa sekcja ekranu „Użytkownicy”: generowanie i lista kodów) |
| `FaceService` | lokalny cache + API | dodanie osoby → `POST face-identities` (wymaga połączenia i roli Admin); dodanie zdjęcia → embeddingi lokalnie, zapis lokalny (`synced = 0`), wysyłka w tle; usunięcie → outbox |
| `IncidentService` | lokalny zapis + wysyłka w tle | zmiana statusu zapisywana lokalnie i do outboxu (`PATCH /incidents/{id}/status`) |
| `CameraService` | bez zmian (JSON) | po dodaniu lub usunięciu kamery wpis `cameras` w outboxie |
| `SettingsService` | bez zmian (JSON) | po zapisie wpis `settings` w outboxie |
| `AlertService` | bez zmian | lokalne powiadomienie w oknie; telefony powiadamia API (etap 3) |

**Zmiany w widokach:**
- Logowanie: e-mail zamiast loginu; informacja „brak połączenia z serwerem” gdy API niedostępne.
- „Użytkownicy”: dane z API, sekcja zaproszeń, bez blokowania kont (zastąpione usuwaniem z rodziny).
- „Znane twarze”: dodawanie osoby z wyborem: członek rodziny albo osoba bez konta; status zdjęć (oczekuje / odrzucone z powodem).
- Ekrany zarządzania przy braku połączenia: tryb tylko do odczytu z lokalnego cache.

**Gotowe, gdy:** dzisiejsze funkcje desktopu działają na danych z API, a po odłączeniu sieci monitoring dalej nagrywa i rozpoznaje domowników.

## Krok 2.5: Testy i zamknięcie etapu 2

- [x] Testy Pythona (`respx`): klient, sesja, outbox (backoff, 4xx bez pętli), wieloetapowa wysyłka incydentu,
      scalanie migawki twarzy (usunięcia, zachowanie niewysłanych), przetwarzanie `Pending` (`tests/test_api_client.py`,
      `tests/test_sync.py`; razem 46 testów).
- [x] Test end-to-end na prawdziwym API (baza `guardian_test`): kreator → import 6 zdjęć i historii → incydent
      z nagraniem → `video-url` z `Range` (206) → fałszywy alarm przez outbox → odłączenie stacji (`revoked`).
      Do tego smoke test GUI: kreator w oknie, wszystkie ekrany, wylogowanie i ponowne logowanie.
- [x] Tryb offline: test `test_offline_incident_sent_after_reconnect_without_duplicates` (respx).
      Do sprawdzenia ręcznie na żywej aplikacji: wyłączone API → 2 incydenty → włączone API.
- [x] Test odłączenia: stan `revoked` → komunikat i powrót do kreatora (dane lokalne zostają).
- [x] README desktopu zaktualizowane (konfiguracja API, kreator, tryb offline).

**Odstępstwa od instrukcji wprowadzone przy implementacji (etap 2):**
- Domyślny adres API to `http://localhost:5138` (profil `http`) — certyfikat deweloperski .NET nie jest zaufany dla Pythona.
- `persons.name` nie jest już unikalne (w API dwie osoby mogą mieć to samo imię); tabelę `persons` przebudowano,
  bo kolumny z kluczem obcym (`user_id`) nie da się usunąć w SQLite.
- Incydenty sprzed podłączenia API dostają stan `local` i są wysyłane tylko po zaznaczeniu „wyślij historię”.
- Zmiana statusu i usunięcie incydentu idą przez outbox, ale wymagają sesji użytkownika (endpointy JWT) —
  wpis czeka, aż ktoś z rodziny się zaloguje.
- Usuwanie incydentu w desktopie tylko dla administratora (tak jak w API).

---

## Kolejność pracy (skrót)

| # | Krok | Zależy od |
|---|---|---|
| 1 | 1.0 Fundamenty | — |
| 2 | 1.1 Konta i JWT | 1.0 |
| 3 | 1.2 Rodziny, członkowie, zaproszenia | 1.1 |
| 4 | 1.3 Stacje i kamery | 1.2 |
| 5 | 1.4 Twarze | 1.3 |
| 6 | 1.5 Incydenty | 1.3 (kamery), 1.4 (profile rozpoznanych) |
| 7 | 2.0 Klient API | 1.1–1.5 |
| 8 | 2.1–2.2 Kreator i migracja lokalnej bazy | 2.0 |
| 9 | 2.3 Synchronizacja w tle | 2.2 |
| 10 | 2.4 Podmiana serwisów i widoków | 2.3 |
| 11 | 2.5 Testy i zamknięcie | wszystko |
