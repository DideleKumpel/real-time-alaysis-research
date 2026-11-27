# Guardian — podsumowanie wykonanych prac

> Stan na 26.10.2026. Dokument zbiera zakres i sposób działania wszystkich modułów systemu.
> Powstał na podstawie historii prac (sesje 19–22.10.2026), commitów i aktualnego kodu.

## 1. Czym jest Guardian

Guardian to inteligentny system monitoringu domu, przygotowany jako praca inżynierska. Kamery podłączone do komputera
są analizowane **lokalnie**:

1. wykrycie ruchu,
2. YOLO szuka osób i głów,
3. DeepFace liczy wektor cech twarzy i porównuje go z bazą domowników.

**Domownik** nie wywołuje alarmu. **Obca osoba** albo **osoba bez widocznej twarzy** powoduje incydent:
- nagranie wideo z 3-sekundowym buforem sprzed zdarzenia,
- wysyłka na serwer,
- powiadomienie push na telefony rodziny,
- możliwość obejrzenia nagrania i oznaczenia zdarzenia.

System ma trzy moduły w jednym repozytorium (monorepo):

| Moduł | Rola | Technologia |
|---|---|---|
| **Guardian.Desktop** | stacja i centrum zarządzania: kamery, analiza AI, nagrania, administracja rodziną | Python 3.11, OpenCV, Ultralytics YOLO, DeepFace, customtkinter, SQLite, httpx |
| **Guardian.API** | serwer: konta, rodziny, stacje, twarze, incydenty, pliki, push, e-maile | .NET 10, ASP.NET Core, EF Core 10, PostgreSQL 18, FirebaseAdmin, MailKit |
| **Guardian.APP** | aplikacja domownika: alerty, wideo, „Moja twarz”, profil | .NET MAUI (Android), CommunityToolkit.Mvvm, MediaElement |

Kolejność prac: najpierw desktop bez serwera, potem API, na końcu aplikacja mobilna.

---

## 2. Przebieg prac (oś czasu)

| Data | Etap / zmiana | Commit |
|---|---|---|
| przed 19.10 | część badawcza: trening i porównanie 8 modeli YOLO (Person&Head), MobileNet SSD, ocena modeli DeepFace, proof of concept desktopu | `b901dac` … `f5c3af6` |
| 19.10 | **Etap 0:** przebudowa desktopu (logika incydentów, wątki, SQLite, baza twarzy, konta, porządki, testy), potem czułość 1–5, wybór modeli, augmentacja | `491a6cb` |
| 19.10 | Projekt bazy danych API, 16 encji EF Core, migracja `InitialCreate` | `6139652` |
| 19.10 | **Etap 1:** API dla stacji (konta JWT, rodziny, parowanie, kamery, twarze, incydenty, pliki), 65 testów | `761b5ed` |
| 19.10 | **Etap 2:** podłączenie desktopu do API (klient, kreator, kolejka offline, synchronizacja w tle) | `be416c8` |
| 20.10 | poprawka przekierowania HTTPS (błąd 307 przy łączeniu) | `ae7b026` |
| 20.10 | **Etap 3:** API dla telefonu („Moja twarz”, odczyty, push FCM, limit logowań, usunięcie konta), szybki start MP4 | `ab788bb` |
| 20.10 | **Etap 4:** szkielet MAUI, potem pełna aplikacja mobilna | `d5f1024`, `6ec299a` |
| 21.10 | mobilna: wiele zdjęć z galerii naraz, poprawka orientacji zdjęć EXIF | `fe443ab` |
| 21.10 | desktop: poprawka listy domowników przy dodawaniu zdjęć | `9d91064` |
| 21.10 | wspólny styl obu aplikacji (paleta, Material Icons, logo) | `db5448f`, `a8ef0a2` |
| 21.10 | desktop: odtwarzacz w aplikacji i notatki przy zdarzeniach | `e32672c` |
| 21.10 | desktop: automatyczne wylogowanie po bezczynności | `5efd59d` |
| 21.10 | desktop: ekran „Mój profil”, API: zmiana e-maila | `1c53f95` |
| 22.10 | desktop: panel „Rodzina i stacja”, mobilna: jasny i ciemny motyw, API: aktywacja konta i reset hasła e-mailem | `be1fa7d` |

---

## 3. Architektura

```text
 ┌──────────── DOM ────────────┐            ┌──────── SERWER ────────┐          ┌──── TELEFON ────┐
 │ kamery USB / RTSP / HTTP    │            │ Guardian.API (.NET 10) │          │ Guardian.APP    │
 │        │                    │  HTTPS     │  ├─ PostgreSQL         │   FCM    │ (MAUI, Android) │
 │ Guardian.Desktop (stacja)   │──────────► │  ├─ magazyn plików     │────────► │                 │
 │  ├─ AI: ruch→YOLO→DeepFace  │ X-Device-  │  ├─ kolejka push       │ ◄────────│ JWT (domownik)  │
 │  ├─ SQLite (cache + outbox) │ Key / JWT  │  └─ wysyłka e-maili    │  REST    │                 │
 │  └─ nagrania .mp4 lokalnie  │ ◄───────── │                        │          │                 │
 └─────────────────────────────┘ face-sync  └────────────────────────┘          └─────────────────┘
```

Najważniejsze zasady:
- **Analiza obrazu tylko na stacji.** Strumień wideo nie opuszcza domu, na serwer trafiają tylko incydenty.
- **Stacja działa offline.** Monitoring i nagrywanie nigdy nie czekają na sieć, a dane wysyłają się po powrocie połączenia.
- **Serwer jest źródłem prawdy** dla kont, rodzin i profili twarzy.
- **Desktop ma dwie tożsamości:** stacja (klucz `X-Device-Key`, działa zawsze w tle) i zalogowany administrator
  (JWT, tylko do ekranów zarządzania).
- **Identyfikatory UUID v7 nadawane przez klienta**, więc ponowienie żądania nie tworzy duplikatu.

---

## 4. Guardian.Desktop — stacja

### 4.1 Funkcje

- **Kreator pierwszego uruchomienia:** adres serwera → konto (logowanie lub rejestracja) → rodzina → sparowanie
  komputera → import danych lokalnych (osoby, zdjęcia, opcjonalnie historia incydentów) → start.
- **Logowanie** e-mailem przez API, z „Nie pamiętasz hasła?” i ponowną wysyłką linku aktywacyjnego.
  Pole hasła z przyciskiem „oko”.
- **Panel główny:** logo, stan połączenia z serwerem, kafelki stanu (monitoring, kamery, nowe incydenty)
  i kafelki nawigacji.
- **Kamery:** dodawanie kamer USB i strumieni RTSP/HTTP, kontrola stanu, podgląd na żywo wielu kamer w siatce
  z nałożonymi wynikami AI.
- **Zdarzenia:**
  - lista z filtrami i miniaturami, stan wysyłki na serwer przy każdym zdarzeniu;
  - odtwarzacz wbudowany w aplikację: „Odtwórz” rozwija wiersz z filmem (pauza, suwak, czas);
  - przyciski Potwierdź / Fałszywy alarm / Przywróć jako nowe / Notatka / Pokaż plik / Usuń (tylko admin)
    są widoczne w trakcie oglądania;
  - notatka do 1000 znaków, zapisywana lokalnie i wysyłana do API.
- **Znane twarze:** osoba bez konta albo domownik z kontem („Imię Nazwisko (email)”), zdjęcia z kamery
  lub z plików, stan każdego zdjęcia (oczekuje, przyjęte, odrzucone z powodem, czeka na wysłanie).
- **Użytkownicy (admin):** lista domowników z API, zakładanie kont (z linkiem aktywacyjnym), zmiana ról,
  usuwanie z rodziny, kody zaproszeń.
- **Rodzina i stacja (admin/właściciel):**
  - zmiana nazwy rodziny i nazwy tego komputera;
  - lista stacji rodziny ze stanem (online, offline, odłączona), ostatnią aktywnością i wersją;
  - odłączanie innych stacji;
  - usunięcie rodziny (tylko właściciel, z potwierdzeniem nazwą).
- **Mój profil:** imię i nazwisko, e-mail (login, potwierdzany hasłem), zmiana hasła.
- **Ustawienia (admin):** czułość 1–5, model twarzy (Facenet512 / Facenet), model YOLO (8 modeli z części
  badawczej z ich mAP i FPS), augmentacja zdjęć, czas automatycznego wylogowania.
- **Automatyczne wylogowanie** po 1–60 min bezczynności (domyślnie 10 min):
  - licznik „Wylogowanie za 9:42” w rogu każdego ekranu;
  - ostrzeżenie 30 s przed końcem z przyciskiem „Pozostań zalogowany”;
  - **monitoring kamer działa dalej po wylogowaniu.**
- **Powiadomienie w oknie** o nowym incydencie z przyciskiem „Zobacz”.

### 4.2 Jak działa wykrywanie (pipeline AI)

Każda kamera ma **dwa wątki**:
- **przechwytywanie:** ciągły odczyt klatek i bufor JPEG z ostatnich 3 s;
- **analiza:** najnowsza klatka, maks. 10 analiz na sekundę.

Kroki analizy:
1. **Ruch:** różnica klatek (próg jasności 25, minimalny udział zmienionych pikseli zależny od czułości).
2. **YOLO** (`best.pt`, klasy 0 = osoba, 1 = głowa) działa tylko przy ruchu albo gdy osoba jest w kadrze,
   i jeszcze 3 s potem. Oszczędza to procesor.
3. **Twarze:** wycinek głowy z YOLO (min. 60 px, do 5 twarzy na klatkę) trafia do **DeepFace** bez dodatkowego
   detektora (backend `skip`). Powstaje wektor cech.
4. **Porównanie** wektora z bazą domowników odległością cosinusową. Wynik klatki: domownik, obcy albo „osoba bez twarzy”.
5. **Tracker zdarzenia** (`event_tracker.py`) zbiera wyniki z wielu klatek. Zdarzenie trwa, dopóki widać osoby:
   kończy się po 3 s bez osób, maksymalnie po 30 s.
6. **Decyzja:**
   - wszyscy rozpoznani jako domownicy → zdarzenie ignorowane, nagranie usuwane;
   - obca twarz w wystarczającej liczbie klatek → incydent „Obca osoba”;
   - osoba bez twarzy → incydent „Osoba bez widocznej twarzy”.
7. **Nagranie:** `ClipRecorder` zapisuje surowe klatki z rzeczywistym FPS, w H.264 (MSMF) z 3 s sprzed zdarzenia.
   Do tego miniatura i wpis w SQLite.

**Reguła większości:** przy jednej osobie w kadrze zdarzenie jest ignorowane, gdy każdą osobę choć raz rozpoznano
jako domownika i klatek „domownik” jest odpowiednio dużo w stosunku do klatek „obcy”. Zmniejsza to liczbę
fałszywych alarmów, gdy ta sama osoba bywa chwilami nierozpoznana.

**Poziomy czułości:**

| Poziom | Próg twarzy | Pewność YOLO | Klatki do incydentu | Reguła większości |
|---|---|---|---|---|
| 1 Bardzo niska | ×1,20 | 0,60 | 8 | domownik ≥ 0,25 × obcy |
| 2 Niska | ×1,10 | 0,50 | 5 | ≥ 0,5 × obcy |
| 3 Średnia (domyślna) | ×1,00 | 0,45 | 3 | ≥ 1 × obcy |
| 4 Wysoka | ×0,95 | 0,40 | 2 | ≥ 2 × obcy |
| 5 Bardzo wysoka | ×0,90 | 0,35 | 1 | wyłączona: każda obca twarz alarmuje |

**Augmentacja:** przy dodaniu zdjęcia zapisywane są też jego warianty o obniżonej jakości. Najbardziej pomaga
wariant niskiej rozdzielczości, bo słabsza kamera ma po prostu mniej pikseli twarzy. Wektory są zapisywane osobno
dla każdego modelu i wariantu, a po zmianie modelu baza przelicza się ze zdjęć.

**Stabilność kamer:** kamery otwierane są po kolei (blokada), przez backend MSMF, a ponowne próby połączenia
są coraz rzadsze (do 60 s). Rozwiązało to awarie aplikacji przy nieistniejącej kamerze.

### 4.3 Dane lokalne i synchronizacja

- **SQLite** (`data/guardian.db`, schemat v4, automatyczna kopia `.bak` przed każdą migracją):
  incydenty (z notatką), osoby, zdjęcia, wektory per model i wariant, kolejka `outbox`.
- **Repozytoria z interfejsami:** widoki i serwisy nie wiedzą, skąd pochodzą dane, co ułatwiło podpięcie API.
- **Klucz stacji** jest w Menedżerze poświadczeń Windows (`keyring`), a sesja administratora tylko w pamięci.
- **`SyncService`** (wątek w tle, pętla co 5 s):
  - heartbeat co 60 s;
  - wysyłka incydentu w 3 krokach: metadane → nagranie → miniatura. Stan zapisywany po każdym kroku, więc
    przerwana wysyłka wznawia się bez duplikatów;
  - przed wysyłką indeks MP4 przenoszony jest na początek pliku (czysty Python, bez ffmpeg), żeby wideo
    szybko startowało na telefonie;
  - kolejka zmian (`outbox`): statusy i notatki incydentów, usunięcia, kamery, ustawienia;
  - synchronizacja twarzy co 30 s: pobranie migawki (304, gdy bez zmian), wysyłka nowych zdjęć, przetwarzanie
    zdjęć `Pending` z telefonów i odesłanie wektorów;
  - bez połączenia ponawia z rosnącym odstępem, błąd 4xx odkłada próbę o godzinę;
  - po odłączeniu stacji na serwerze: komunikat i powrót do kreatora.

---

## 5. Guardian.API — serwer

### 5.1 Baza danych (PostgreSQL, EF Core, nazwy `snake_case`)

17 tabel, migracje `InitialCreate`, `Stage1Changes`, `Stage3Changes`, `AccountEmails`:

| Obszar | Tabele |
|---|---|
| Konta | `users`, `refresh_tokens`, `account_tokens` (linki aktywacyjne i resetu, w bazie tylko skrót) |
| Rodziny | `families`, `family_members` (rola per rodzina: Owner / Admin / Member, powiadomienia), `family_invitations` |
| Stacje | `devices` (skrót klucza, ostatnia aktywność, ustawienia jsonb, `revoked_at`), `cameras` |
| Twarze | `face_identities` (właściciel: użytkownik **albo** rodzina, wymuszone przez CHECK; zgoda RODO), `face_samples` (status Pending / Accepted / Rejected), `face_embeddings` (`real[]`, unikalne: zdjęcie + model + wariant) |
| Incydenty | `incidents`, `incident_identities`, `incident_reads` |
| Pozostałe | `stored_files` (dostawca + klucz pliku + SHA-256, bez stałych URL), `push_tokens`, `audit_logs` |

Reguły w bazie:
- usunięcie użytkownika kasuje kaskadowo jego profil twarzy, zdjęcia i wektory (RODO);
- usunięcie stacji, kamery lub pliku **nie** kasuje incydentów, tylko czyści odwołanie.

### 5.2 Endpointy (prefiks `/api/v1`)

| Grupa | Endpointy | Kto |
|---|---|---|
| Logowanie | `POST auth/register`, `login`, `refresh`, `logout`, `resend-confirmation`, `forgot-password`, `reset-password` | wszyscy |
| Profil | `GET/PATCH me`, `POST me/email`, `POST me/password`, `DELETE me` | zalogowany |
| Rodziny | `POST families`, `GET families/mine`, `GET/PATCH/DELETE families/{id}`, `POST families/join` | członek / admin / owner |
| Członkowie | `GET/POST families/{id}/members`, `PATCH/DELETE …/members/me`, `PATCH/DELETE …/members/{userId}` | admin (siebie: każdy) |
| Zaproszenia | `POST/GET/DELETE families/{id}/invitations` | admin |
| Stacje (admin) | `POST/GET families/{id}/devices`, `PATCH/DELETE …/{deviceId}`, `POST …/rotate-key` | admin |
| Stacja (klucz) | `GET devices/me`, `PUT heartbeat`, `GET/PUT settings`, `PUT cameras` | stacja |
| Twarze (admin) | `GET/POST/PATCH/DELETE families/{id}/face-identities` | admin |
| Twarze (stacja) | `POST/DELETE devices/me/face-samples`, `GET …/file`, `POST …/result`, `PUT …/embeddings`, `GET devices/me/face-sync` | stacja |
| Incydenty (stacja) | `POST devices/me/incidents`, `PUT …/{id}/video`, `PUT …/{id}/thumbnail` | stacja |
| Incydenty (ludzie) | `GET incidents`, `GET unread-count`, `POST {id}/read`, `POST read-all`, `GET {id}`, `GET {id}/video-url`, `PATCH {id}/status`, `DELETE {id}` | członek (usuwanie: admin) |
| Pliki | `GET files/{id}` (podpisany link) | posiadacz linku |
| Moja twarz | `GET me/face`, `POST consent`, `GET/POST samples`, `DELETE samples/{id}`, `DELETE me/face` | zalogowany |
| Push | `POST me/push-tokens`, `DELETE me/push-tokens/{token}` | zalogowany |
| Strony HTML | `GET account/confirm-email`, `GET/POST account/reset-password` | z linku w mailu |

Dodatkowo `/health`, dokumentacja OpenAPI pod `/scalar/v1` i plik `Guardian.API.http` z pełnym scenariuszem.

### 5.3 Jak działa

- **Uwierzytelnianie:**
  - JWT ważny 15 min, refresh token 30 dni z rotacją;
  - ponowne użycie starego refresh tokenu unieważnia wszystkie sesje użytkownika;
  - stacje logują się nagłówkiem `X-Device-Key` (klucz `gdk_…`, w bazie tylko skrót).
- **Uprawnienia** sprawdzane przy każdym żądaniu. Osoba spoza rodziny dostaje 404, a w rodzinie zawsze zostaje
  co najmniej jeden Owner.
- **Błędy** zawsze w formacie ProblemDetails ze stałym polem `code`, które klienci tłumaczą na polskie komunikaty.
- **Pliki:**
  - na dysku serwera (`storage/families/{rodzina}/…`);
  - pobieranie przez podpisane linki HMAC, ważne 15 min, z obsługą `Range` (przewijanie wideo);
  - upload wideo strumieniowy, do 200 MB;
  - typ obrazu sprawdzany po zawartości pliku, a nie po deklaracji.
- **Twarze:**
  - profil należy do **osoby**, a nie do rodziny;
  - wektor policzony raz przez dowolną stację trafia gotowy do stacji wszystkich rodzin tej osoby;
  - liczy się ponownie tylko przy innym modelu;
  - zmiany podbijają `face_data_version` rodziny, a stacja dostaje 304, gdy nic się nie zmieniło.
- **Push:**
  - kolejka w pamięci i `PushDispatcher` w tle, więc stacja nie czeka na Firebase;
  - powiadomienia idą tylko do domowników z włączonymi powiadomieniami;
  - nieważne tokeny są usuwane;
  - osobny push „zdjęcie twarzy przyjęte / odrzucone”.
- **Odczyty:** licznik nieprzeczytanych, lista osób, które widziały zdarzenie. Zdarzenia sprzed dołączenia do
  rodziny nie liczą się jako nowe.
- **Limit żądań:** 10 na minutę dla logowania, rejestracji, odświeżania i dołączania kodem (429 + `Retry-After`).
- **E-maile (MailKit):**
  - link aktywacyjny ważny 48 h, a logowanie działa dopiero po aktywacji (można to wyłączyć);
  - reset hasła linkiem ważnym 1 h, jednorazowym; po zmianie hasła wszystkie urządzenia są wylogowywane;
  - odpowiedź na „nie pamiętam hasła” jest zawsze taka sama, więc nie da się sprawdzić, czy adres ma konto;
  - domyślnie maile zapisywane są jako `.eml` w `mail-outbox/`, a prawdziwy SMTP włącza się w `appsettings.Local.json`.
- **Usunięcie konta:** ostatni Owner rodziny z innymi członkami dostaje 409. Rodzina, w której jest jedynym
  członkiem, znika razem z kontem i plikami.
- **Sekrety** (connection string, klucze JWT i podpisu, SMTP) są tylko w `appsettings.Local.json`, poza gitem.

---

## 6. Guardian.APP — aplikacja mobilna (Android)

### 6.1 Funkcje

- **Start:** odtworzenie sesji bez ponownego logowania, ustawienie adresu serwera ze sprawdzeniem połączenia.
- **Konto:**
  - rejestracja (z informacją o linku aktywacyjnym) i logowanie;
  - „Nie pamiętasz hasła?” i „Wyślij link aktywacyjny”;
  - zmiana hasła (aplikacja od razu loguje się nowym), usunięcie konta.
- **Rodzina:** dołączenie kodem zaproszenia, przełączanie rodzin, lista domowników, opuszczenie rodziny.
- **Zdarzenia:**
  - lista grupowana po dniach, doczytywana przy przewijaniu;
  - filtry, licznik nieprzeczytanych, „Oznacz wszystkie”.
- **Szczegóły zdarzenia:**
  - odtwarzanie nagrania; po wygaśnięciu linku aplikacja pobiera nowy i wznawia od tego samego miejsca;
  - Potwierdź / Fałszywy alarm / Przywróć z notatką, Usuń (admin);
  - lista osób, które widziały zdarzenie.
- **Moja twarz:**
  - zgoda RODO, zdjęcie z aparatu lub kilka naraz z galerii (do limitu 10);
  - przed wysłaniem telefon sprawdza zdjęcie;
  - lista zdjęć ze statusem, usunięcie wszystkich danych twarzy.
- **Profil:** powiadomienia osobno dla każdej rodziny, motyw jasny / ciemny / systemowy, adres serwera, wylogowanie.
- **Powiadomienia push (FCM):** kod gotowy, włącza się sam po dodaniu `google-services.json`.

### 6.2 Jak działa

- **Podział projektu:**
  - `Guardian.APP.Core` (czysty .NET 10, bez MAUI, testowalny): klient API, sesja, stronicowanie zdarzeń,
    odczyt orientacji JPEG. DTO i enumy są linkowane wprost z `Guardian.API/Models`, więc zmiana kontraktu
    w API od razu wychodzi przy kompilacji aplikacji;
  - `Guardian.APP` (MAUI): MVVM (CommunityToolkit.Mvvm), Shell z zakładkami, widoki XAML, kod Androida.
- **Tokeny:** `AuthTokenHandler` przy odpowiedzi 401 odświeża token **raz** dla wszystkich równoległych żądań.
  Refresh token jest w `SecureStorage`, access token tylko w pamięci.
- **Przygotowanie zdjęcia twarzy na telefonie** (`FacePhotoProcessor`):
  - własny odczyt orientacji EXIF (wbudowany w Androida zawodził) i obrót lub odbicie;
  - zmniejszenie i usunięcie metadanych EXIF;
  - detektor twarzy Androida w kilku rozmiarach obrazu (640, 400, 256 px);
  - za ciemne zdjęcie albo kilka twarzy → zdjęcie pomijane;
  - brak twarzy albo za mała twarz → ostrzeżenie „Wyślij mimo to”, bo ostateczną ocenę robi stacja.
- **Przetwarzanie zdjęcia:** zdjęcie trafia na serwer jako `Pending`. Stacja rodziny pobiera je, YOLO szuka głowy,
  DeepFace liczy wektory, a wynik (Accepted albo Rejected z powodem) wraca na serwer i do telefonu jako push.
- **Motywy:** dwie palety (`DarkTheme.xaml`, `LightTheme.xaml`) z tymi samymi nazwami kolorów, podmieniane w locie
  (`DynamicResource`). `ThemeService` zapamiętuje wybór i ustawia kolory paska systemowego.
- **Wygląd wspólny z desktopem:** ta sama paleta, ikony Google Material Icons (Apache 2.0), font Open Sans,
  logo „tarcza z obiektywem” jako ikona aplikacji i ekran startowy, komponent `StatusBanner` na komunikaty.
- Ruch po `http://` jest dozwolony tylko w wersji Debug (do testów w sieci lokalnej, profil `lan` w API).

---

## 7. Część badawcza (wybór modeli)

- **Detekcja osób i głów:** 8 modeli YOLO (v8, v10, v11, YOLO26) wytrenowanych na zbiorze Person&Head
  (10 000 zdjęć). Przykładowo YOLOv8m: mAP@0.5 = 0,778 (14 FPS CPU), YOLO26s: 0,754 (29 FPS CPU),
  YOLOv8n: 0,625 (53 FPS CPU). Wszystkie modele można wybrać w ustawieniach stacji.
- **Rozpoznawanie twarzy na wycinkach z YOLO:** 12 klatek domownika ze słabszej kamery i 298 osób obcych z LFW:

  | Model | Augmentacja | Domownik rozpoznany | Obcy uznani za domownika |
  |---|---|---|---|
  | Facenet512 (wybrany) | nie / tak | 58% / 75% | 0% / 0% |
  | Facenet | nie / tak | 25% / 42% | 0% / 4% |
  | ArcFace (odrzucony) | nie / tak | 100% / 100% | 77% / 82% |

  ArcFace wymaga wyrównanej twarzy, więc nie nadaje się do wycinków głowy z YOLO.

---

## 8. Testy

| Moduł | Testy | Rodzaj |
|---|---|---|
| Guardian.API | 94 | integracyjne na prawdziwym PostgreSQL (baza `guardian_test`), m.in. współdzielenie wektorów między rodzinami, push w tle, aktywacja i reset hasła |
| Guardian.Desktop | 64 | jednostkowe (pipeline, tracker, serwisy, migracje bazy, klient API z `respx`, synchronizacja, profil, rodzina, pole hasła) |
| Guardian.APP.Core | 33 | jednostkowe (sesja i odświeżanie tokenu, klient API, stronicowanie, orientacja JPEG, aktywacja konta) |

Dodatkowo scenariusze end-to-end na działającym serwerze:
- desktop: kreator, import, incydent z nagraniem 34 MB, przewijanie (206), fałszywy alarm przez kolejkę, odłączenie stacji;
- telefon → stacja: zdjęcie `Pending`, przetworzenie, push;
- aplikacja mobilna na emulatorze Androida: 19 + 7 sprawdzeń.

---

## 9. Ograniczenia i dalsze kroki

**Znane ograniczenia:**
- Desktop **nie pobiera** statusów i notatek ustawionych w telefonie. Synchronizacja incydentów działa tylko desktop → API.
- Lokalne nagrania nie są automatycznie czyszczone. Katalog `recordings` rośnie.
- Push nie był sprawdzony na prawdziwym telefonie, bo wymaga projektu Firebase (`pl.guardian.app`).
- „Fałszywy alarm” nie uczy systemu. Ta sama osoba wywoła alarm ponownie, dopóki nie dodamy jej zdjęć.
- Wymiana klucza stacji jest w API, ale celowo nie ma jej w desktopie: trwająca wysyłka starym kluczem
  zostałaby uznana za odłączenie stacji.
- Inne stacje przyjmują wektory bez weryfikacji, a zmiana sposobu wycinania twarzy unieważniłaby stare wektory
  (proponowane: wersja potoku w nazwie modelu, np. `Facenet512@v1`).
- Zmiany e-maila nie ma w aplikacji mobilnej (API ją obsługuje).

**Etap 5 (planowany):** Docker Compose (API + PostgreSQL), HTTPS z certyfikatem i wdrożenie poza siecią domową,
dziennik operacji administracyjnych (`audit_logs`), retencja nagrań na serwerze.

**Proponowane rozszerzenia:** pobieranie statusów z API do desktopu, „Fałszywy alarm → dodaj twarz do profilu”,
czyszczenie lokalnych nagrań po N dniach z ochroną potwierdzonych, statystyka fałszywych alarmów na panelu
jako miara precyzji przy różnych poziomach czułości.
