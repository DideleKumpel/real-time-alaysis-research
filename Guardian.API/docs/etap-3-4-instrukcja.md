# Etapy 3–4: instrukcja wykonania

Instrukcja krok po kroku dla kolejnych etapów z [api-plan.md](api-plan.md):

- **Etap 3:** API dla aplikacji mobilnej (Guardian.API, .NET 10),
- **Etap 4:** aplikacja mobilna Guardian.APP (.NET MAUI, Android).

Kontynuacja [etap-1-2-instrukcja.md](etap-1-2-instrukcja.md) — obowiązują te same konwencje (ścieżki `/api/v1`,
ProblemDetails z `code`, UUID v7, „zasób spoza rodziny → 404”). Schemat bazy: [database-design.md](database-design.md).
Każdy krok ma sekcję **Gotowe, gdy**.

---

# Funkcjonalności aplikacji mobilnej

Aplikacja jest przeznaczona dla **domowników** (rola Member, ale działa też dla Admin/Owner). Zarządzanie stacjami,
kamerami, kontami domowników i profilami osób bez konta zostaje w aplikacji desktopowej.

| # | Obszar | Funkcjonalność | MVP |
|---|---|---|---|
| 1 | Konto | rejestracja, logowanie, automatyczne odnowienie sesji, wylogowanie | ✔ |
| 2 | Konto | edycja imienia i nazwiska, zmiana hasła | ✔ |
| 3 | Konto | usunięcie konta razem z danymi biometrycznymi (RODO, wymóg Google Play) | ✔ |
| 4 | Rodzina | dołączenie do rodziny kodem zaproszenia (8 znaków) | ✔ |
| 5 | Rodzina | przełączanie między rodzinami, lista domowników (podgląd), opuszczenie rodziny | ✔ |
| 6 | Zdarzenia | lista incydentów (miniatura, kamera, stacja, czas, powód, status), przewijanie bez końca | ✔ |
| 7 | Zdarzenia | filtry: wszystkie / nieprzeczytane / nowe / potwierdzone / fałszywe alarmy; licznik nieprzeczytanych | ✔ |
| 8 | Zdarzenia | szczegóły: odtwarzanie nagrania z przewijaniem, rozpoznani domownicy, kto i kiedy oznaczył | ✔ |
| 9 | Zdarzenia | oznaczenie: potwierdzone / fałszywy alarm / z powrotem „nowe”, notatka | ✔ |
| 10 | Zdarzenia | automatyczne oznaczenie jako przeczytane po otwarciu; „oznacz wszystkie jako przeczytane” | ✔ |
| 11 | Zdarzenia | usunięcie incydentu (tylko Admin/Owner) | — |
| 12 | Powiadomienia | push o nowym incydencie w ciągu kilku sekund; dotknięcie otwiera szczegóły | ✔ |
| 13 | Powiadomienia | włączanie/wyłączanie powiadomień osobno dla każdej rodziny | ✔ |
| 14 | Powiadomienia | push „Twoje zdjęcie twarzy zostało przyjęte / odrzucone” | — |
| 15 | Moja twarz | zgoda na przetwarzanie danych biometrycznych (ekran z informacją RODO) | ✔ |
| 16 | Moja twarz | kreator 3–5 zdjęć z kontrolą jakości na telefonie (jedna twarz, wielkość, kąt, oświetlenie) | ✔ |
| 17 | Moja twarz | lista zdjęć ze statusem: czeka na stację / przyjęte / odrzucone z powodem | ✔ |
| 18 | Moja twarz | usunięcie zdjęcia; usunięcie wszystkich danych twarzy | ✔ |
| 19 | Ustawienia | adres serwera (tylko wersja deweloperska), informacje o aplikacji, polityka prywatności | ✔ |
| 20 | Offline | ostatnio pobrana lista zdarzeń widoczna bez sieci, czytelne komunikaty o braku połączenia | — |

Poza zakresem (świadomie): podgląd kamer na żywo (wymagałby strumieniowania ze stacji przez serwer),
reset hasła e-mailem (wymaga usługi wysyłki poczty — hasło może ustawić administrator przez desktop),
zarządzanie stacjami i kontami domowników z telefonu.

---

# ETAP 3: API dla aplikacji mobilnej

## Ogólne zasady

- Telefon używa **wyłącznie JWT** (jak ekrany desktopu). Endpointy „moje” są pod `/me/...`.
- Nowe kody błędów:

| HTTP | code | Kiedy |
|---|---|---|
| 403 | `consent_required` | wysyłka zdjęcia bez zgody na przetwarzanie danych biometrycznych |
| 409 | `sample_limit` | przekroczony limit zdjęć twarzy (10) |
| 409 | `owner_must_transfer` | usunięcie konta ostatniego Ownera rodziny, w której są inni członkowie |
| 429 | `too_many_requests` | limit prób logowania/rejestracji |

## Krok 3.0: Zmiany w bazie i środowisko dla telefonu

### Migracja `Stage3Changes`

| Zmiana | Po co |
|---|---|
| `push_tokens` + `device_label` (100), `app_version` (32), `created_at` | lista telefonów użytkownika, diagnostyka |
| indeks `incident_reads (user_id, incident_id)` | szybki licznik nieprzeczytanych |
| `face_samples` — bez zmian (`source = Mobile`, `status = Pending` już istnieją) | |

### Dostęp telefonu do lokalnego API (deweloperski)

- Emulator Androida: `http://10.0.2.2:5138` (adres hosta). W wersji debug aplikacji zezwolić na ruch bez TLS
  (`network_security_config` tylko dla debug).
- Telefon fizyczny w tej samej sieci Wi-Fi: profil `lan` w `launchSettings.json` (`http://0.0.0.0:5138`)
  + reguła zapory Windows dla portu 5138.
- Spoza sieci domowej (prezentacja): tunel HTTPS (Cloudflare Tunnel / ngrok) albo wdrożenie z etapu 5.
- Linki do plików (`video-url`, miniatury) są budowane z adresu żądania — działają przez tunel bez zmian
  (w razie potrzeby `UseForwardedHeaders`).

### Ograniczanie liczby żądań (przeniesione z etapu 5 — API staje się publiczne)

- `AddRateLimiter`: `POST /auth/login`, `/auth/register`, `/auth/refresh`, `/families/join` — np. 10 żądań/min
  na adres IP (okno przesuwne). Odpowiedź 429 `too_many_requests` z nagłówkiem `Retry-After`.

**Gotowe, gdy:** emulator i telefon w sieci lokalnej otwierają `/health`, a 11. logowanie w ciągu minuty dostaje 429.

---

## Krok 3.1: „Moja twarz”

### Elementy

| Warstwa | Elementy |
|---|---|
| Services | `MyFaceService` (zgoda, zdjęcia, usunięcie danych) — korzysta z `FaceIdentityRepository`, `FaceSampleRepository`, `IFileStorage`, `FamilyAccessService` |
| Controllers | `MyFaceController` (`/me/face/*`) |
| Dtos | `MyFaceDto`, `MyFaceSampleDto` |

### Reguły

- Profil twarzy konta jest jeden na użytkownika i jest rozpoznawany we **wszystkich jego rodzinach**
  (wektory liczy jedna stacja, pozostałe dostają je w `face-sync` — test `UserProfileVectors_ReachSecondFamilyWithoutRecomputation`).
- Zgoda: `POST /me/face/consent` tworzy profil (`consent_at`, `consent_given_by_id = użytkownik`). Jeśli profil założył
  wcześniej administrator rodziny, endpoint zapisuje zgodę samego użytkownika (nadpisuje `consent_given_by_id`).
- Zdjęcie z telefonu trafia jako **`Pending`** — przetwarza je stacja (już zaimplementowane w desktopie:
  YOLO → wycięcie głowy → DeepFace → `POST .../result`). Telefon nie liczy wektorów.
- Walidacja pliku: JPEG/PNG ≤ 5 MB, sprawdzenie sygnatury pliku (magic bytes), a nie tylko `Content-Type`.
  Telefon wysyła zdjęcie już przeskalowane (dłuższy bok ≤ 1600 px) i bez metadanych EXIF (prywatność: GPS).
- Limit 10 zdjęć na profil (licząc `Pending` i `Accepted`).
- Każda zmiana → `BumpForIdentityAsync` (wszystkie rodziny użytkownika).
- `stationsAvailable` w odpowiedzi: czy w którejkolwiek rodzinie użytkownika jest aktywna stacja (online w ciągu 3 min).
  Bez stacji zdjęcie zostaje `Pending` — aplikacja pokazuje „czeka na komputer z Guardian”.

### Endpointy

| Metoda i ścieżka | Żądanie | Odpowiedź | Cel i wymagania |
|---|---|---|---|
| `GET /me/face` | — | 200 `MyFaceDto` | `{hasProfile, consentAt, acceptedCount, pendingCount, rejectedCount, maxSamples, stationsAvailable}` |
| `POST /me/face/consent` | — | 200 `MyFaceDto` | idempotentne |
| `GET /me/face/samples` | — | 200 `MyFaceSampleDto[]` | `{id, status, rejectionReason, createdAt, processedAt, imageUrl}` (`imageUrl` podpisany, 15 min) |
| `POST /me/face/samples` | multipart `file` + opcjonalnie `id` (UUID v7 z telefonu) | 201 `MyFaceSampleDto` / 200 | idempotentne po `id`; 403 `consent_required`; 409 `sample_limit`; 413/415 |
| `DELETE /me/face/samples/{id}` | — | 204 | usuwa plik i wektory |
| `DELETE /me/face` | — | 204 | usuwa profil, wszystkie zdjęcia, pliki i wektory; zgoda wycofana |

**Testy:** zgoda idempotentna; wysyłka bez zgody → 403; zdjęcie `Pending` pojawia się w `face-sync` stacji każdej
rodziny użytkownika z `needsEmbeddings = true`; po `result` stacji A stacja B dostaje gotowe wektory; limit 10;
plik z rozszerzeniem .jpg, ale innej treści → 415; `DELETE /me/face` usuwa pliki z magazynu i profil znika z migawek;
cudzy `sampleId` → 404.

**Gotowe, gdy:** zdjęcie wysłane przez Scalar jako użytkownik zostaje przetworzone przez działający desktop
i ta osoba przestaje wywoływać alarm przed kamerą.

---

## Krok 3.2: Odczyty incydentów

| Metoda i ścieżka | Odpowiedź | Cel i wymagania |
|---|---|---|
| `GET /incidents?...&unreadOnly=true` | jak dotąd + `isRead` w każdym elemencie | `isRead` liczone per użytkownik (`incident_reads`) |
| `POST /incidents/{id}/read` | 204 | idempotentne (drugi raz bez błędu); Member rodziny |
| `POST /incidents/read-all?familyId=` | 204 `{marked}` | wszystkie widoczne incydenty (lub jednej rodziny) |
| `GET /incidents/unread-count` | 200 `{total, families: [{familyId, count}]}` | plakietka na ikonie aplikacji i zakładkach rodzin |
| `GET /incidents/{id}` | + `isRead`, `readBy: [{userId, firstName, readAt}]` | kto z domowników już widział zdarzenie |

- Incydent zgłoszony przed dołączeniem użytkownika do rodziny nie liczy się jako nieprzeczytany
  (`started_at < joined_at` → traktowany jak przeczytany).

**Testy:** licznik maleje po `read`; `read` cudzego incydentu → 404; `unreadOnly` z kursorem; `read-all` dla jednej rodziny
nie zmienia drugiej.

---

## Krok 3.3: Powiadomienia push (Firebase Cloud Messaging)

### Elementy

| Warstwa | Elementy |
|---|---|
| Infrastructure/Push | `IPushSender` (`SendAsync(tokens, PushMessage)` → lista nieważnych tokenów), `FcmPushSender` (Firebase Admin SDK), `NullPushSender` (gdy wyłączone) |
| Infrastructure/Options | `PushOptions`: `Enabled`, `CredentialsPath` (plik konta serwisowego **poza gitem**), `AndroidChannelId` = `alerts` |
| Services | `IncidentNotifier` (zastępuje `LoggingIncidentNotifier`): tylko wrzuca zdarzenie do `Channel<PushJob>` |
| Services | `PushDispatcher : BackgroundService` — czyta kanał, wybiera odbiorców, wysyła, usuwa nieważne tokeny |
| Controllers | `PushTokensController` (`/me/push-tokens`) |

**Włączenie (27.12):** w `appsettings.json` jest `Push:Enabled = true` i `Push:CredentialsPath =
secrets/firebase-service-account.json` (ścieżka względna od katalogu `Guardian.API`, katalog `secrets/` w `.gitignore`).
Gdy plik klucza istnieje, wysyłka idzie przez `FcmPushSender`; gdy go brak, API startuje normalnie z `LoggingPushSender`
i ostrzeżeniem w logu. Aplikacja mobilna włącza FCM sama po dodaniu `Guardian.APP/Platforms/Android/google-services.json`.

### Reguły

- Odpowiedź dla stacji (`POST /devices/me/incidents`) **nie czeka** na FCM — tylko zapis do kanału w pamięci.
- Odbiorcy: członkowie rodziny incydentu z `notifications_enabled = true`, wszystkie ich tokeny.
- Treść: tytuł „Obca osoba — Wejście” / „Osoba bez widocznej twarzy — Wejście”, treść „Komputer salon · 21:47”;
  dane: `{type: "incident", incidentId, familyId}`. Android: kanał `alerts`, priorytet wysoki;
  iOS: dźwięk, `interruption-level: time-sensitive`. Bez danych osobowych i bez obrazu w treści powiadomienia.
- Token zgłoszony przez FCM jako nieważny (`Unregistered`, `InvalidArgument`) jest usuwany.
- Błąd przejściowy FCM: jedna ponowna próba po 5 s, potem log. Po restarcie API niewysłane powiadomienia przepadają
  (świadome uproszczenie — incydent i tak jest widoczny w aplikacji).
- Opcjonalnie: push `{type: "face_sample", sampleId, status}` po `result` stacji (funkcja nr 14).

### Endpointy

| Metoda i ścieżka | Żądanie | Odpowiedź | Cel i wymagania |
|---|---|---|---|
| `POST /me/push-tokens` | `{token, platform: "Android"/"Ios", deviceLabel?, appVersion?}` | 204 | upsert po `token`; token innego użytkownika (zmiana konta na telefonie) przechodzi na bieżącego |
| `DELETE /me/push-tokens/{token}` | — | 204 | przy wylogowaniu; idempotentne |
| `PATCH /families/{id}/members/me` | `{notificationsEnabled}` | 200 | istnieje od etapu 1 |

**Testy:** `FakePushSender` w `ApiFactory` zapisuje wiadomości; incydent → wiadomość do członków z włączonymi
powiadomieniami (bez wyłączonych i bez innych rodzin); nieważny token usunięty; przeniesienie tokenu między kontami;
wysyłka nie blokuje odpowiedzi (sender z opóźnieniem 5 s, odpowiedź < 1 s).

**Gotowe, gdy:** incydent z działającego desktopu powoduje push na telefonie w ciągu kilku sekund.

---

## Krok 3.4: Konto z telefonu

| Metoda i ścieżka | Żądanie | Odpowiedź | Cel i wymagania |
|---|---|---|---|
| `DELETE /me` | `{password}` | 204 | usunięcie konta (RODO, wymóg sklepu Google Play): kaskadowo członkostwa, profil twarzy z plikami, tokeny push. Ostatni Owner rodziny z innymi członkami → 409 `owner_must_transfer`; rodzina bez innych członków jest usuwana razem z kontem |
| `GET /me/families/{id}/members` | — | 200 | alias istniejącego `GET /families/{id}/members` (bez zmian — Member ma podgląd) |

Istniejące i używane przez telefon bez zmian: `register`, `login`, `refresh`, `logout`, `GET/PATCH /me`, `POST /me/password`,
`POST /families/join`, `GET /families/mine`, `DELETE /families/{id}/members/me`, `GET /incidents...`, `video-url`, `status`.

---

## Krok 3.5: Wideo na telefonie

- `video-url` (podpisany, 15 min, `Range`) działa bez zmian — odtwarzacze Androida (ExoPlayer) i iOS (AVPlayer)
  pobierają fragmenty przez `Range`.
- **Do sprawdzenia:** nagrania z OpenCV (MSMF) mają indeks `moov` na końcu pliku — odtwarzacz musi najpierw pobrać koniec
  pliku. Jeśli start odtwarzania na telefonie jest wolny, desktop przed wysyłką przepisuje plik z `moov` na początku
  (`ffmpeg -c copy -movflags +faststart`, bez ponownego kodowania).
- Miniatury: `thumbnailUrl` w liście wygasa po 15 min — aplikacja zapamiętuje obraz pod kluczem `fileId`, nie pod URL-em.

---

## Krok 3.6: Zamknięcie etapu 3

- [x] Wszystkie testy przechodzą: API 88 (22 nowe: „Moja twarz”, odczyty, push, usunięcie konta, limit prób),
      desktop 48 (nowy: przeniesienie indeksu MP4).
- [x] Scenariusz `.http` uzupełniony o kroki 15–25 (zgoda, zdjęcie, push, odczyty, usunięcie danych i konta).
- [x] Test end-to-end na prawdziwym API (`guardian_test`) z kodem desktopu: zgoda → zdjęcie z „telefonu” `Pending`
      → przetworzenie przez stację → `Accepted` na telefonie → incydent → push (log) → odczyt (licznik 1 → 0).
- [x] `database-design.md` zaktualizowany o `Stage3Changes`, konfigurację Firebase i profil `lan`.
- [ ] Prawdziwy push na telefon — wymaga projektu Firebase (klucz konta serwisowego) i aplikacji z etapu 4.

**Odstępstwa od instrukcji wprowadzone przy implementacji (etap 3):**
- Granica „nieprzeczytane od dołączenia” liczona od `incidents.created_at` (zapis w API), a nie od `started_at` —
  zdarzenie nagrane offline i wysłane później jest nadal „nowe” dla osoby, która dołączyła w międzyczasie.
- `POST /incidents/read-all` zwraca 200 `{marked}` (liczba oznaczonych), a nie 204.
- Alias `GET /me/families/{id}/members` pominięty — telefon używa istniejącego `GET /families/{id}/members`.
- FCM adresowany tokenami rejestracyjnymi (`Tokens`); FirebaseAdmin 3.7 oznacza je jako przestarzałe na rzecz
  identyfikatorów instalacji (`Fids`) — zmiana do rozważenia, gdy aplikacja mobilna będzie z nich korzystać.
- Sygnatura pliku (magic bytes) sprawdzana także przy zdjęciach wysyłanych przez stację, nie tylko z telefonu.
- **Krok 3.5:** nagrania z OpenCV rzeczywiście mają `moov` na końcu. Desktop przed wysyłką przenosi indeks przed dane
  (`app/utils/mp4_faststart.py`, czysty Python bez ffmpeg; klatki bez zmian — sprawdzone na nagraniu 174 klatek).
- Push „zdjęcie przyjęte / odrzucone” (funkcja nr 14) zrobiony od razu — tylko dla zdjęć z telefonu.

---

# ETAP 4: aplikacja mobilna (Guardian.APP, .NET MAUI)

## Krok 4.0: Technologia i struktura ✔

**Decyzja: .NET MAUI (C#), tylko Android.** Ten sam język i ekosystem co API; kontrakty (DTO, enumy) są wspólne —
aplikacja kompiluje pliki z `Guardian.API/Models` (linki, nie kopie), więc zmiana kontraktu w API od razu wychodzi
przy kompilacji aplikacji. iOS/Mac pominięte (wymagają Maca i konta Apple Developer).

```text
Guardian.APP/                         (w repozytorium głównym — monorepo)
├── Guardian.APP.slnx
├── Guardian.APP.Core/                net10.0, bez zależności od MAUI — testowalne zwykłymi testami .NET
│   ├── Api/                          ApiHttp (błędy → wyjątki), AuthApi (bez tokenu), GuardianApi (z tokenem),
│   │                                 AuthTokenHandler (wspólne odświeżanie przy 401), ErrorMessages (kod → komunikat PL)
│   ├── Session/                      SessionService (logowanie, rejestracja, odtworzenie sesji), ITokenStore, TokenState
│   └── Contracts/ (linki)            Guardian.API/Models/Enums/*.cs, Dtos/{Auth,Family,Incident,Mobile}Dtos.cs
├── Guardian.APP.Core.Tests/          xUnit: odświeżanie tokenu, równoległe żądania, wygaśnięcie sesji, mapowanie błędów
└── Guardian.APP/                     MAUI (net10.0-android), identyfikator `pl.guardian.app`
    ├── Services/                     SecureTokenStore (SecureStorage → Android Keystore), PreferencesServerSettings
    ├── ViewModels/                   CommunityToolkit.Mvvm ([ObservableProperty], [RelayCommand])
    ├── Views/                        XAML z kompilowanymi wiązaniami (x:DataType)
    └── AppShell, Routes, MauiProgram rejestracja zależności (DI), trasy Shell
```

| Zadanie | Narzędzie w MAUI |
|---|---|
| MVVM | `CommunityToolkit.Mvvm` |
| HTTP + odświeżanie tokenu | `HttpClient` + `DelegatingHandler` (`AuthTokenHandler`) |
| Refresh token | wbudowane `SecureStorage` (Android Keystore); access token tylko w pamięci |
| Adres serwera | `Preferences` (domyślnie emulator `http://10.0.2.2:5138`) |
| Odtwarzacz wideo | `CommunityToolkit.Maui.MediaElement` (krok 4.5) |
| Powiadomienia FCM | `Plugin.Firebase.CloudMessaging` albo powiązania `Xamarin.Firebase.Messaging` (krok 4.6) |
| Aparat | wbudowane `MediaPicker.CapturePhotoAsync` |
| Kontrola twarzy na telefonie | powiązania ML Kit (`Xamarin.Google.MLKit.FaceDetection`), tylko Android (krok 4.7) |
| Skalowanie zdjęcia, usunięcie EXIF | SkiaSharp (dekodowanie i ponowne kodowanie JPEG usuwa metadane) |

**Uwagi środowiskowe (sprawdzone przy budowie szkieletu):**
- Zainstalowany workload MAUI to 10.0.20, a `CommunityToolkit.Maui` 15 wymaga MAUI ≥ 10.0.90 (błąd NU1605).
  Rozwiązane bez aktualizacji workloadu: tylko pakiet `CommunityToolkit.Maui.MediaElement` 10.0.0 i jawne
  `Microsoft.Maui.Controls` 10.0.60.
- Po zmianie pakietów Androida potrzebny bywa czysty build (usunięcie `obj/`, wcześniej zatrzymanie `aapt2`/`java` i
  `dotnet build-server shutdown`) — inaczej błędy `javac`/`aapt2` o brakujących klasach i zasobach AndroidX.
- Wersja Debug używa szybkiego wdrażania — biblioteki leżą w katalogu danych aplikacji. **Nie używać `adb shell pm clear`**
  (aplikacja przestaje się uruchamiać do ponownej instalacji). Czyszczenie sesji: `adb shell run-as pl.guardian.app rm -rf shared_prefs`.
- Ruch bez TLS (`http://`) dozwolony tylko w Debug (`[Application(UsesCleartextTraffic = true)]` pod `#if DEBUG`).

## Krok 4.1: Szkielet i klient API ✔

- `AuthTokenHandler`: dokleja access token; przy 401 **jedno** wspólne odświeżenie (równoległe żądania czekają na ten
  sam refresh — `SemaphoreSlim` + porównanie użytego tokenu), potem ponowienie z buforowaną treścią żądania.
- Odrzucone odświeżenie (401/403) → wyczyszczenie tokenu, zdarzenie `SessionExpired` → ekran logowania.
- Brak sieci / timeout / 5xx → `ApiUnavailableException`; 4xx → `ApiException` z `code`; przekierowanie 3xx → komunikat
  z adresem docelowym (jak w desktopie).
- Kody błędów API → polskie komunikaty (`ErrorMessages`, te same co w `Guardian.Desktop/app/api/errors.py`).

**Gotowe:** 13 testów `Guardian.APP.Core.Tests` (odświeżenie przy 401, jedno odświeżenie przy 3 równoległych żądaniach,
wygaśnięcie sesji, odtworzenie sesji: brak tokenu / poprawny / serwer niedostępny, wylogowanie bez sieci, mapowanie błędów).

## Krok 4.2: Logowanie i konto ✔

- Start: odtworzenie sesji z refresh tokenu (bez sieci: „Spróbuj ponownie” / zmiana adresu serwera).
- Logowanie, rejestracja, adres serwera ze sprawdzeniem `GET /health`.
- Profil: imię i nazwisko, zmiana hasła (API unieważnia wtedy wszystkie sesje — aplikacja od razu loguje się nowym
  hasłem, więc użytkownik zostaje zalogowany), wylogowanie, usunięcie konta (hasło + potwierdzenie).
- `SessionCoordinator`: po zalogowaniu odświeża rodziny i rejestruje telefon do powiadomień; przy wylogowaniu
  wyrejestrowuje token, kończy sesję i czyści stan.

## Krok 4.3: Rodziny ✔

- Brak rodziny → dołączenie 8-znakowym kodem (lista zdarzeń); kolejne rodziny — kodem w profilu.
- Wybór rodziny nad listą zdarzeń („Wszystkie rodziny” przy więcej niż jednej); domownicy (podgląd); opuszczenie rodziny.
- Przełącznik powiadomień osobno dla każdej rodziny (`PATCH /families/{id}/members/me`, cofnięcie przy błędzie).
- `FamilyState` (Core): rodziny i role — m.in. przycisk „Usuń zdarzenie” tylko dla Admin/Owner.

## Krok 4.4: Lista zdarzeń ✔

- `IncidentFeed` (Core, testowany): stronicowanie kursorem bez duplikatów, filtry Wszystkie / Nieprzeczytane / Nowe /
  Potwierdzone / Fałszywe alarmy, nagłówki dni („Dzisiaj”, „Wczoraj”, data po polsku).
- Lista grupowana po dniach, doczytywanie przy przewinięciu (`RemainingItemsThreshold`), przeciągnięcie = odświeżenie,
  miniatury (podpisany URL), kropka „nieprzeczytane”, licznik i „Oznacz wszystkie”.
- Zmiany ze szczegółów (odczyt, status, usunięcie) docierają na listę komunikatem (`WeakReferenceMessenger`) — bez przeładowania.
- **Uwaga:** pola wyboru (Picker) muszą być nad listą, nie w nagłówku `CollectionView` — na Androidzie nagłówek jest
  przebudowywany z zawartością listy i Picker tracił zaznaczenie (pole puste mimo wartości w ViewModelu).

## Krok 4.5: Szczegóły zdarzenia i wideo ✔

- `MediaElement` (CommunityToolkit.Maui.MediaElement 10.0.0, `Microsoft.Maui.Controls` przypięte na 10.0.60 — bez
  aktualizacji workloadu); podpisany URL pobierany dopiero przy „Odtwórz”; po wygaśnięciu (błąd odtwarzania) nowy URL
  i przewinięcie do zapamiętanej pozycji. Odtwarzacz zatrzymywany przy wyjściu z ekranu.
- Dane: kamera, stacja (i rodzina przy kilku), czas i czas trwania, liczba osób, rozpoznani domownicy, kto i kiedy oznaczył,
  kto widział; notatka; Potwierdź / Fałszywy alarm / Przywróć jako nowe; Usuń (Admin/Owner, z potwierdzeniem).
- Wejście w szczegóły = `POST /incidents/{id}/read`.

## Krok 4.6: Powiadomienia — gotowe w kodzie, czeka na projekt Firebase

- Kanał `alerts` (wysoki priorytet) tworzony w `MainActivity`; dotknięcie powiadomienia (extras `incidentId`)
  → szczegóły zdarzenia, także przy zamkniętej aplikacji (po odtworzeniu sesji) i przy działającej (`OnNewIntent`).
- **Firebase włączany warunkowo**: gdy w projekcie jest `Platforms/Android/google-services.json` (poza gitem),
  kompilacja dodaje stałą `FIREBASE`, pakiety `Xamarin.Firebase.Messaging` i usługę `GuardianMessagingService`
  (nowy token → `POST /me/push-tokens`; wiadomość przy otwartej aplikacji → powiadomienie + odświeżenie listy).
  Bez pliku aplikacja działa bez powiadomień (`NoPushTokenProvider`).
- Sprawdzone: gałąź Firebase kompiluje się bez błędów i ostrzeżeń (z przykładowym plikiem konfiguracyjnym).
  Firebase pociąga starsze AndroidX `*.Ktx` niż MAUI — przypięte zgodne wersje (inaczej zdublowane klasy przy kompilacji).
- Firebase Messaging 25 oznacza tokeny rejestracyjne jako przestarzałe (przejście na FID), ale powiązanie .NET nie ma
  jeszcze zamiennika — używamy tokenów, tak jak API (FirebaseAdmin).
- **Do zrobienia przez właściciela projektu:** projekt Firebase z aplikacją `pl.guardian.app` → `google-services.json`
  do `Platforms/Android/`; klucz konta serwisowego → `Push:Enabled`/`Push:CredentialsPath` w API.

## Krok 4.7: Moja twarz ✔

1. Zgoda RODO (tekst na ekranie) → `POST /me/face/consent`.
2. Zdjęcie z aparatu (`MediaPicker.CapturePhotoAsync`) albo galerii (`PickPhotosAsync`).
3. Przetwarzanie na telefonie (`FacePhotoProcessor`, Android): obrót wg EXIF, skalowanie do 1600 px, JPEG 85% bez
   metadanych (sprawdzone: brak segmentu EXIF w wysłanym pliku), kontrola jakości wbudowanym `android.media.FaceDetector`
   (bez dodatkowych bibliotek): dokładnie jedna twarz, wielkość twarzy, jasność. Zdjęcie z problemem nie jest wysyłane.
   **Zmiana względem planu:** zamiast ML Kit — wbudowany detektor Androida (brak oceny kąta głowy i otwartych oczu;
   ostateczną ocenę i tak robi stacja, która odrzuca zdjęcie z powodem).
4. Wysyłka z własnym UUID v7 (ponowienie bez duplikatu); lista zdjęć ze statusem, ostrzeżenie, gdy żadna stacja nie działa.
5. Usunięcie zdjęcia; „Usuń wszystkie dane twarzy”.

## Krok 4.8: Testy i wydanie

- [x] Testy jednostkowe `Guardian.APP.Core`: 21 (sesja i odświeżanie tokenu, mapowanie błędów, stronicowanie i filtry
      listy, nagłówki dni, multipart zdjęcia, usunięcie konta, kodowanie tokenu w ścieżce).
- [x] Test na emulatorze (Pixel 7, API 36) z API na `guardian_test`, sterowany przez `adb`/`uiautomator` — 26 sprawdzeń:
      rejestracja i dołączenie kodem; 23 zdarzenia: licznik, grupa „Dzisiaj”, kolejność, doczytanie drugiej strony;
      szczegóły i **odtwarzanie nagrania** (ExoPlayer: stan PLAYING); fałszywy alarm (widoczny w API, lista zaktualizowana);
      filtr; zgoda, odrzucenie ciemnego zdjęcia na telefonie, wysyłka zdjęcia twarzy (Pending, JPEG bez EXIF);
      przełącznik powiadomień i domownicy; „Oznacz wszystkie”; zmiana imienia; zmiana hasła z ponownym zalogowaniem;
      opuszczenie rodziny; usunięcie konta; wylogowanie.
- [x] Znalezione i poprawione dzięki testom na emulatorze: puste pola wyboru (Picker w nagłówku listy); awaria aplikacji
      przy małym zdjęciu (Android zwraca ten sam obiekt bitmapy przy skalowaniu „do tego samego rozmiaru”, który był
      zwalniany dwukrotnie) — teraz każda bitmapa zwalniana raz, a błąd przetwarzania daje komunikat zamiast awarii.
- [ ] Powiadomienia push na prawdziwym urządzeniu — po założeniu projektu Firebase.
- [ ] Test ręczny end-to-end na telefonie z działającym desktopem: incydent → push → wideo; zdjęcie z telefonu →
      przetworzone przez stację → osoba rozpoznawana przez kamerę.
- [ ] Wydanie: `dotnet publish -f net10.0-android -c Release` z własnym kluczem podpisu (keystore poza gitem), HTTPS.

---

## Kolejność pracy (skrót)

| # | Krok | Zależy od | Stan |
|---|---|---|---|
| 1 | 3.0–3.6 API dla telefonu | — | ✔ |
| 2 | 4.0–4.1 Szkielet aplikacji i klient API | — | ✔ |
| 3 | 4.2–4.4 Konto, rodziny, lista zdarzeń | 4.1 | ✔ |
| 4 | 4.5 Szczegóły i wideo | — | ✔ |
| 5 | 4.6 Powiadomienia | projekt Firebase | kod gotowy, czeka na `google-services.json` |
| 6 | 4.7 Moja twarz | 4.1 | ✔ |
| 7 | 4.8 Testy i wydanie | wszystko | testy ✔, wydanie — do zrobienia |

## Decyzje

| Temat | Decyzja |
|---|---|
| Technologia aplikacji | .NET MAUI (C#), tylko Android |
| Repozytorium | monorepo — `Guardian.APP/` obok `Guardian.API/` i `Guardian.Desktop/` |
| Identyfikator aplikacji | `pl.guardian.app` (ten sam w projekcie Firebase) |
| Projekt Firebase (FCM) | do założenia: aplikacja Android, `google-services.json` (aplikacja) i klucz konta serwisowego (API, poza gitem) |
| iOS | poza zakresem pracy — architektura (Core bez MAUI) go nie wyklucza |
| Dostęp spoza sieci domowej | do prezentacji tunel HTTPS; docelowo wdrożenie z etapu 5 |
| Reset hasła e-mailem | poza zakresem; hasło ustawia administrator (desktop) albo użytkownik po zalogowaniu |
