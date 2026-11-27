# Guardian.API — projekt bazy danych i założenia

Notatki projektowe dla modułu API (ASP.NET Core, .NET 10, PostgreSQL 18, EF Core).
System składa się z trzech modułów:

- **Guardian.Desktop**: stacja z kamerami, analiza AI i nagrania incydentów,
- **Guardian.API**: konta, rodziny, zdarzenia, pliki, powiadomienia,
- **Guardian.Mobile**: aplikacja zwykłego członka rodziny.

Plan implementacji etapami: [api-plan.md](api-plan.md).

---

## 1. Założenia projektowe

1. **Twarz należy do osoby, nie do rodziny.** Użytkownik dodaje zdjęcia raz, do swojego profilu.
   Każda rodzina, do której należy, automatycznie go rozpoznaje. Po odejściu z rodziny przestaje być rozpoznawany.
2. **Osoby bez konta** (dziecko, babcia) mają profil twarzy przypisany do rodziny.
   Tabela `face_identities` należy **albo** do użytkownika, **albo** do rodziny.
3. **Embeddingi liczy desktop, nie API.** .NET nie uruchomi DeepFace, a wektory różnych modeli są
   nieporównywalne. API przechowuje zdjęcia, a desktop pobiera je, liczy embeddingi swoim modelem
   (SFace + warianty augmentacji) i odsyła wynik. System używa jednego modelu, więc embedding ma tylko kolumnę `variant`.
4. **W bazie zapisujemy klucz pliku, nie stały URL.** Tabela `stored_files` przechowuje `provider` i `object_key`,
   a API generuje krótko ważny podpisany URL na żądanie. Zmiana magazynu (dysk → MinIO/S3/Azure)
   nie wymaga migracji danych.
5. **Desktop to „urządzenie”, nie użytkownik.** Uwierzytelnia się kluczem API przypisanym do rodziny,
   więc wysyła incydenty także wtedy, gdy nikt nie jest zalogowany.
6. **Klucze UUID v7** (`Guid.CreateVersion7()`): sortowalne po czasie, można je generować po stronie klienta.
7. **Wszystkie daty w UTC** (`timestamptz`).
8. **RODO:** dane biometryczne wymagają zgody (`consent_at`). Usunięcie konta kasuje kaskadowo
   profil twarzy, zdjęcia i embeddingi.

---

## 2. Tabele

### Konta i rodziny

| Tabela | Kolumny | Uwagi |
|---|---|---|
| `users` | id, email (unique), password_hash, first_name, last_name, is_active, created_at, last_login_at | |
| `refresh_tokens` | id, user_id, token_hash, expires_at, revoked_at, created_at | logowanie JWT |
| `families` | id, name, face_data_version (int), created_at | `face_data_version` rośnie przy każdej zmianie twarzy członków; desktop odpytuje tylko tę wartość |
| `family_members` | **PK (family_id, user_id)**, role (`Owner`/`Admin`/`Member`), notifications_enabled, joined_at | rola zależy od rodziny |
| `family_invitations` | id, family_id, code (unique), email?, role, invited_by, expires_at, accepted_by?, accepted_at? | dołączanie z telefonu kodem lub linkiem |

### Stacje i kamery

| Tabela | Kolumny | Uwagi |
|---|---|---|
| `devices` | id, family_id, name, api_key_hash, last_seen_at, app_version, settings (jsonb: czułość, model YOLO, augmentacja), revoked_at? | komputer z Guardian.Desktop; `revoked_at` = odłączona (klucz nie działa, historia zostaje) |
| `cameras` | id, device_id, local_id (`cam-1`), name, is_active; unique (device_id, local_id) | |

### Twarze

| Tabela | Kolumny | Uwagi |
|---|---|---|
| `face_identities` | id, user_id? (unique), family_id?, display_name, consent_at, consent_given_by_id? (FK users, SetNull), created_at; **CHECK: dokładnie jedno z user_id / family_id** | tworzona automatycznie przy pierwszym zdjęciu użytkownika |
| `face_samples` | id, identity_id, file_id → stored_files, source (`mobile`/`desktop`/`upload`), status (`Pending`/`Accepted`/`Rejected`), rejection_reason, processed_at, processed_by_device_id, created_by, created_at | jedno zdjęcie twarzy |
| `face_embeddings` | id, sample_id, variant, vector (`real[]`, 128 elementów — SFace); unique (sample_id, variant) | liczone przez desktop |

Zbiór znanych twarzy rodziny:

```sql
SELECT ... FROM face_identities fi
WHERE fi.family_id = @familyId
   OR fi.user_id IN (SELECT user_id FROM family_members WHERE family_id = @familyId)
```

### Zdarzenia, pliki, powiadomienia

| Tabela | Kolumny | Uwagi |
|---|---|---|
| `incidents` | id, family_id, device_id, camera_id, reason (`UnknownFace`/`NoFace`), status (`New`/`Confirmed`/`FalseAlarm`), started_at, ended_at, persons_count, video_file_id?, thumbnail_file_id?, reviewed_by?, reviewed_at?, note, created_at | indeksy (family_id, started_at DESC), (family_id, status) |
| `incident_identities` | PK (incident_id, identity_id) | rozpoznani domownicy w zdarzeniu |
| `incident_reads` | PK (incident_id, user_id), read_at | „nowe” liczone osobno dla każdego członka |
| `stored_files` | id, provider (`Local`/`S3`/`AzureBlob`), bucket, object_key, content_type, size_bytes, sha256, duration_seconds?, uploaded_at?, created_at | nagrania, miniatury, zdjęcia twarzy |
| `push_tokens` | id, user_id, platform, token (unique), device_label?, app_version?, created_at, last_seen_at | powiadomienia FCM; token przechodzi na nowe konto przy przelogowaniu na tym samym telefonie |
| `audit_logs` (opcjonalnie) | id, user_id?, device_id?, action, entity, entity_id, created_at, details (jsonb) | kto usunął nagranie, kto zmienił rolę |

---

## 3. Uprawnienia

| Akcja | Member (telefon) | Admin / Owner |
|---|---|---|
| Rejestracja, logowanie, własny profil | ✅ | ✅ |
| Dołączenie do rodziny kodem, opuszczenie rodziny | ✅ | ✅ |
| Lista i szczegóły zdarzeń rodziny, odtworzenie lub pobranie nagrania | ✅ | ✅ |
| Oznaczenie zdarzenia: potwierdzone / fałszywy alarm | ✅ | ✅ |
| Dodawanie i usuwanie **własnych** zdjęć twarzy | ✅ | ✅ |
| Powiadomienia włączone lub wyłączone dla rodziny | ✅ | ✅ |
| Usuwanie zdarzeń, zapraszanie i usuwanie członków, zmiana ról | ❌ | ✅ |
| Profile twarzy osób bez konta, kamery, stacje, ustawienia AI | ❌ | ✅ |

API sprawdza uprawnienia przy każdym żądaniu. Zasób spoza rodziny użytkownika zwraca 404,
a zdjęcia twarzy można zmieniać tylko we własnym profilu (`identity.user_id == zalogowany`).

---

## 4. Przepływ: dodanie własnych zdjęć z telefonu

```
TELEFON                          API                                DESKTOP
1. Zgoda RODO (raz)  ─────────▶  face_identities.consent_at
2. Kreator 3–5 zdjęć (przód,
   lekko w lewo/prawo); ML Kit
   sprawdza: 1 twarz, rozmiar,
   ostrość
3. Upload  ───────────────────▶  stored_files + face_samples
                                 status = Pending
                                 families.face_data_version++ ──▶ 4. Polling (~30 s): zmiana wersji?
                                                                 5. Pobiera zdjęcie → YOLO (głowa)
                                                                    → DeepFace (embeddingi wariantów)
                                 ◀──────────────────────────────  6. Accepted + embeddingi
                                                                    albo Rejected + powód
7. Telefon pokazuje status:
   przetwarzanie / gotowe / odrzucone
```

Przypadki szczególne:

- **Desktop offline:** zdjęcia czekają jako `Pending` i zostaną przetworzone, gdy stacja będzie online.
- **Kilka stacji lub rodzin:** zdjęcie jest wspólne. Każda stacja dolicza tylko brakujące embeddingi dla
  swojego modelu, tak jak `ensure_embeddings` w desktopie.
- **Zdjęcia dodane przed dołączeniem do rodziny** przetwarzają się po dołączeniu, więc rozpoznawanie działa automatycznie.
- **Usunięcie zdjęcia:** embeddingi znikają kaskadowo, rośnie `face_data_version`, desktop się synchronizuje.
- **Alternatywa na przyszłość:** mikroserwis w Pythonie przy API, który liczy embeddingi od razu (wymaga serwera z mocą obliczeniową).

## 5. Przepływ: alert

1. Desktop tworzy incydent (`POST`), a nagranie wysyła osobno. Gdy upload się nie uda, ponawia go,
   a incydent już istnieje.
2. API wysyła push FCM do członków rodziny z `notifications_enabled = true`.
3. Kliknięcie w powiadomienie otwiera szczegóły zdarzenia.
4. Wideo odtwarzane jest przez podpisany URL ważny około 15 minut, z obsługą żądań `Range` (przewijanie).

---

## 6. Endpointy

**Telefon (JWT użytkownika):**

```
POST   /auth/register | /auth/login | /auth/refresh
POST   /families/join                 { code }
GET    /families/mine
GET    /incidents?familyId&status&page
GET    /incidents/{id}
GET    /incidents/{id}/video-url
PATCH  /incidents/{id}/status
POST   /incidents/{id}/read
POST   /me/face/consent
GET    /me/face/samples
POST   /me/face/samples               (multipart)
DELETE /me/face/samples/{id}
POST   /me/push-tokens
```

**Desktop (klucz urządzenia):**

```
GET    /devices/me/face-sync?version=          zmiany w bazie twarzy rodziny
GET    /devices/me/face-samples/{id}/file
POST   /devices/me/face-samples/{id}/result    Accepted + embeddingi / Rejected + powód
POST   /devices/me/incidents                   metadane incydentu
PUT    /devices/me/incidents/{id}/video        upload nagrania
PUT    /devices/me/cameras                     synchronizacja listy kamer
```

---

## 7. Decyzje

| Temat | Decyzja |
|---|---|
| Silnik bazy | **PostgreSQL 18** (lokalnie, usługa `postgresql-x64-18`, port 5432) |
| Przechowywanie plików | do potwierdzenia: lokalny dysk serwera za `IFileStorage`, później MinIO/Azure |
| Kilka rodzin na użytkownika | do potwierdzenia: schemat to obsługuje, kwestia ograniczeń w UI |
| Wektory embeddingów | `real[]` (pgvector niezainstalowany i niepotrzebny, bo porównanie odbywa się na desktopie) |

---

## 8. Struktura projektu

```text
Guardian.API/Guardian.API/
├── Controllers/      endpointy HTTP: walidacja wejścia, wywołanie serwisu, kod odpowiedzi
├── Services/         logika biznesowa (uprawnienia w rodzinie, przepływ zdjęć i incydentów)
├── Repositories/     dostęp do bazy przez EF Core (zapytania, zapis)
├── Models/
│   ├── Entities/     klasy mapowane na tabele (User, Family, Incident, ...)
│   ├── Dtos/         obiekty żądań i odpowiedzi API (nie ujawniają encji, np. password_hash)
│   └── Enums/        FamilyRole, IncidentStatus, IncidentReason, FaceSampleStatus, ...
├── Data/             GuardianDbContext, konfiguracje encji, migracje
└── Infrastructure/   sprawy przekrojowe: Auth/ (JWT, klucz stacji), Errors/ (ProblemDetails),
                      Storage/ (pliki, podpisane URL-e), Options/, OpenApi/
```

Kierunek zależności: Controllers → Services → Repositories → Data. Kontrolery nie używają DbContext bezpośrednio.

## 9. Lokalna baza deweloperska

- **Rola `guardian`:** tylko „Can login” (bez superuser, create roles i create databases).
- **Baza `guardian`:** właścicielem jest rola `guardian`.
- **Connection string:** w `Guardian.API/appsettings.Local.json`. Plik jest ignorowany przez git
  (`Guardian.API/.gitignore`) i wczytywany w `Program.cs`. Na nowym komputerze utwórz go ręcznie:

  ```json
  {
    "ConnectionStrings": {
      "Guardian": "Host=localhost;Port=5432;Database=guardian;Username=guardian;Password=<haslo>"
    },
    "Jwt": { "SigningKey": "<co najmniej 32 losowe znaki>" },
    "Storage": { "SigningKey": "<co najmniej 32 losowe znaki>" }
  }
  ```

- **Utworzenie roli i bazy od zera** (jako `postgres`, w pgAdmin 4 albo w `psql`):

  ```sql
  CREATE ROLE guardian WITH LOGIN PASSWORD '<haslo>';
  CREATE DATABASE guardian OWNER guardian ENCODING 'UTF8';
  ```

  `psql` nie ma w PATH: `& "C:\Program Files\PostgreSQL\18\bin\psql.exe" -U postgres -h localhost`.

- **Narzędzia i pakiety (dodawane przy implementacji):**

  ```powershell
  dotnet tool install --global dotnet-ef
  dotnet add package Npgsql.EntityFrameworkCore.PostgreSQL
  dotnet add package Microsoft.EntityFrameworkCore.Design
  ```

- **Tabele tworzą migracje EF Core:** `dotnet ef database update` (migracje `InitialCreate`, `Stage1Changes`).
- **Migracja `Stage1Changes` (etap 1):** `devices.revoked_at` oraz `face_identities.consent_given_by_id`.
- **Migracja `Stage3Changes` (etap 3):** `push_tokens.device_label`, `app_version`, `created_at`
  oraz indeks `incident_reads (user_id, incident_id)` dla licznika nieprzeczytanych.
- **Powiadomienia push (opcjonalne lokalnie):** domyślnie `Push:Enabled = false` — wiadomości trafiają do logu.
  Aby wysyłać przez Firebase, dopisz do `appsettings.Local.json` (plik klucza poza repozytorium):

  ```json
  "Push": { "Enabled": true, "CredentialsPath": "C:\\sekrety\\guardian-firebase.json" }
  ```

- **Telefon w sieci domowej:** profil `lan` (`dotnet run --launch-profile lan`, adres `http://<IP komputera>:5138`)
  i reguła zapory Windows dla portu 5138. Emulator Androida: `http://10.0.2.2:5138`.
- **Baza testowa `guardian_test`:** testy integracyjne (`Guardian.API.Tests`) biorą connection string
  z `appsettings.Local.json` i podmieniają bazę na `guardian_test` (albo ze zmiennej `GUARDIAN_TEST_CONNECTION`).
  Rola `guardian` nie może tworzyć baz, więc utwórz ją raz jako `postgres`:

  ```sql
  CREATE DATABASE guardian_test OWNER guardian ENCODING 'UTF8';
  ```

  Migracje wykonują się automatycznie przy starcie testów; przed każdym testem Respawn czyści tabele.
  Testy odmawiają działania na schemacie `public` bazy `guardian`, żeby nie skasować danych deweloperskich.
