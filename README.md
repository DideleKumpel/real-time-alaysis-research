# Guardian — inteligentny system monitoringu domu

## W skrócie

Guardian to system monitoringu domowego, który **nagrywa i zgłasza tylko to, co istotne**: obcą osobę albo osobę
bez widocznej twarzy. Komputer z podłączonymi kamerami analizuje obraz lokalnie — wykrywa ruch, sylwetki i głowy (YOLO)
oraz rozpoznaje twarze domowników (DeepFace). Domownik przed kamerą nie wywołuje alarmu. Gdy pojawi się ktoś obcy,
system zapisuje nagranie z kilkusekundowym buforem sprzed zdarzenia, wysyła je na serwer, a domownicy dostają
powiadomienie na telefon i mogą obejrzeć wideo oraz oznaczyć zdarzenie.

System składa się z trzech modułów:

| Moduł | Rola | Technologia | Stan |
|---|---|---|---|
| **Guardian.Desktop** | stacja: kamery, analiza AI, nagrania | Python 3.11, OpenCV, Ultralytics YOLO, DeepFace, customtkinter | gotowy |
| **Guardian.API** | serwer: konta, rodziny, zdarzenia, pliki, twarze, powiadomienia | .NET 10, ASP.NET Core, EF Core, PostgreSQL | gotowy (etapy 1–3) |
| **Guardian.APP** | aplikacja domownika: alerty, wideo, „moja twarz” | .NET MAUI (Android), wspólne DTO z API | gotowa (push po konfiguracji Firebase) |

---

## Problem i cel

Typowy monitoring nagrywa każdy ruch: domowników, zwierzęta, zmiany oświetlenia. Użytkownik dostaje dziesiątki
powiadomień dziennie i przestaje na nie reagować. Celem pracy jest system, który:

- odróżnia **domowników od osób obcych** dzięki rozpoznawaniu twarzy,
- traktuje osobno **osobę, której twarzy nie widać** (np. zakryta, odwrócona) — to sytuacja podejrzana,
- działa **na zwykłym komputerze z kamerami USB lub IP**, bez wysyłania strumienia wideo do chmury,
- **działa bez internetu** (nagrywanie i rozpoznawanie lokalnie), a serwer służy do powiadamiania rodziny,
- przechowuje dane biometryczne zgodnie z RODO (zgoda, możliwość usunięcia).

---

## Jak to działa

### Wykrycie zdarzenia (stacja)

```text
kamera ──► wykrycie ruchu ──► YOLO: osoby i głowy ──► wycięcie twarzy ──► DeepFace: wektor cech
                                                                              │
                                     porównanie z bazą twarzy domowników ◄────┘
                                                   │
               ┌───────────────────────────────────┼──────────────────────────────┐
         wszyscy rozpoznani                  obca twarz                    osoba bez twarzy
       → zdarzenie ignorowane,         → incydent „Obca osoba”      → incydent „Osoba bez
         nagranie usuwane                                                widocznej twarzy”
```

1. Każda kamera ma dwa wątki: przechwytywanie (ciągły bufor ok. 3 s) i analizę (najnowsza klatka).
2. YOLO uruchamia się tylko przy ruchu albo gdy w kadrze jest osoba — oszczędza to procesor.
3. Zdarzenie trwa, dopóki widać osoby (maks. 30 s). Decyzja zapada na podstawie wielu klatek, a nie jednej —
   ta sama osoba bywa chwilami nierozpoznana, więc stosowana jest reguła większości.
4. Incydent (nagranie H.264, miniatura, metadane) jest zapisywany **lokalnie** i pokazywany w aplikacji.

### Powiadomienie rodziny (serwer i telefon)

```text
stacja ──(metadane → nagranie → miniatura)──► Guardian.API ──(FCM)──► telefony domowników
  │  offline: kolejka lokalna, wysyłka po powrocie połączenia            │
  │                                                                       ▼
  └────────────── status zdarzenia (potwierdzone / fałszywy alarm) ◄── aplikacja mobilna
```

- Stacja wysyła incydent etapami; każdy etap jest **idempotentny** (identyfikatory UUID v7 nadawane lokalnie),
  więc przerwane połączenie nie tworzy duplikatów.
- Serwer powiadamia domowników w tle (Firebase Cloud Messaging); nagranie odtwarzane jest przez krótko ważny,
  podpisany link z obsługą przewijania.

### Baza twarzy

- Domownik dodaje **własne zdjęcia z telefonu** (po wyrażeniu zgody). Zdjęcie trafia na serwer jako „oczekujące”.
- Pierwsza stacja z rodziny domownika **liczy wektor cech** (YOLO → wycięcie twarzy → DeepFace, 7 wariantów
  jakości obrazu) i odsyła go na serwer.
- Pozostałe stacje — także w innych rodzinach domownika — **dostają gotowe wektory** przy synchronizacji (co 30 s),
  bez ponownego liczenia. Rozpoznawanie zawsze działa na lokalnej kopii bazy, więc nie zależy od sieci.
- Osoby bez konta (np. małe dziecko) dodaje administrator rodziny w aplikacji desktopowej.

---

## Funkcje

### Guardian.Desktop — stacja

- kreator pierwszego uruchomienia: adres serwera, konto, rodzina, sparowanie komputera, import danych lokalnych,
- obsługa wielu kamer (USB i strumienie RTSP/HTTP), podgląd na żywo z wynikami AI,
- zdarzenia: lista, odtwarzanie, oznaczanie (potwierdzone / fałszywy alarm), stan wysyłki na serwer,
- znane twarze: osoby z kontem i bez konta, zdjęcia z kamery lub z plików, stan przetwarzania,
- użytkownicy: zakładanie kont domowników, role, kody zaproszeń,
- ustawienia AI: czułość 1–5, model rozpoznawania twarzy (Facenet512 / Facenet), model YOLO, augmentacja,
- synchronizacja w tle z trybem offline; po odłączeniu stacji w serwerze — powrót do kreatora.

### Guardian.API — serwer

- konta (JWT z rotacją tokenów odświeżania i wykrywaniem ich ponownego użycia), rodziny, role Owner/Admin/Member,
  zaproszenia jednorazowym kodem,
- parowanie stacji kluczem (w bazie tylko skrót), odłączanie i wymiana klucza, heartbeat, lista kamer, ustawienia,
- baza twarzy: profile, zdjęcia, wektory per model i wariant, migawka dla stacji (`304`, gdy bez zmian),
- incydenty: zapis idempotentny, strumieniowy upload wideo (do 200 MB), lista z kursorem, statusy, odczyty,
- pliki przez podpisane linki (HMAC, wygasające, obsługa `Range`),
- powiadomienia push, limit prób logowania, usunięcie konta i danych biometrycznych (RODO),
- dokumentacja OpenAPI (Scalar), health check, błędy w formacie ProblemDetails ze stałym kodem.

### Guardian.APP — aplikacja domownika (etap 4)

Rejestracja i logowanie, dołączenie do rodziny kodem, lista zdarzeń z licznikiem nieprzeczytanych, odtwarzanie
nagrań, oznaczanie zdarzeń, powiadomienia push, „Moja twarz” (zgoda, kreator 3–5 zdjęć z kontrolą jakości,
statusy zdjęć, usunięcie danych), usunięcie konta.

---

## Najważniejsze decyzje projektowe

| Decyzja | Uzasadnienie |
|---|---|
| Analiza obrazu na stacji, nie na serwerze | prywatność (obraz nie opuszcza domu, dopóki nie ma incydentu), brak kosztów GPU w chmurze, działanie offline |
| Lokalna baza SQLite jako cache i kolejka wysyłki | monitoring nigdy nie czeka na sieć; dane wysyłane po powrocie połączenia |
| Serwer jako źródło prawdy dla kont, rodzin i twarzy | spójny stan dla wielu stacji i telefonów |
| Jeden profil twarzy na konto, współdzielony między rodzinami | wektor liczony raz, wszystkie stacje rozpoznają tę samą osobę tak samo |
| Identyfikatory UUID v7 nadawane przez klienta | ponowienie wysyłki nie tworzy duplikatów; sortowanie po id = po czasie |
| W bazie klucz pliku, a nie adres URL | linki generowane na żądanie, krótko ważne; możliwa zmiana magazynu plików |
| Zgoda, kaskadowe usuwanie, `DELETE /me/face` | dane biometryczne wymagają szczególnej ochrony (RODO) |

---

## Część badawcza

Repozytorium zawiera też badania, na których oparto wybór modeli:

- **Detekcja osób i głów** — 8 modeli YOLO (v8, v10, v11, YOLO26) wytrenowanych na zbiorze Person&Head
  (10 000 zdjęć). Najlepsze wyniki (fragment tabeli porównawczej):

  | Model | mAP@0.5 | Precyzja | Czułość | FPS (CPU) | FPS (GPU) | Rozmiar |
  |---|---|---|---|---|---|---|
  | YOLOv8m | 0.778 | 0.871 | 0.713 | 14.3 | 97.9 | 52 MB |
  | YOLOv11m | 0.776 | 0.864 | 0.717 | 13.4 | 82.7 | 41 MB |
  | YOLO26m | 0.776 | 0.869 | 0.714 | 12.7 | 100.8 | 44 MB |
  | YOLO26s | 0.754 | 0.852 | 0.689 | 28.6 | 106.5 | 20 MB |
  | YOLOv8n | 0.625 | 0.674 | 0.580 | 53.0 | 113.3 | 6 MB |

- **Rozpoznawanie twarzy na wycinkach głowy z YOLO** (6 zdjęć domownika, klatki z innej kamery, 298 osób obcych
  ze zbioru LFW):

  | Model | Augmentacja | Rozpoznanie domownika | Obcy uznani za domownika |
  |---|---|---|---|
  | Facenet512 | nie / tak | 58% / 75% | 0% / 0% |
  | Facenet | nie / tak | 25% / 42% | 0% / 4% |
  | ArcFace (odrzucony) | nie / tak | 100% / 100% | 77% / 82% |

  Augmentacja (warianty zdjęcia o obniżonej jakości, głównie niska rozdzielczość) poprawia rozpoznawanie
  z kamer o słabszej ostrości. ArcFace wymaga wyrównanej twarzy, więc nie nadaje się do wycinków z YOLO.

---

## Stan prac

| Etap | Zakres | Stan |
|---|---|---|
| 0 | aplikacja desktopowa bez serwera (detekcja, rozpoznawanie, nagrania, UI) | ✔ |
| 1 | API dla stacji: konta, rodziny, parowanie, twarze, incydenty, pliki | ✔ |
| 2 | podłączenie aplikacji desktopowej do API (kreator, synchronizacja, tryb offline) | ✔ |
| 3 | API dla telefonu: „moja twarz”, odczyty, powiadomienia push, usunięcie konta | ✔ |
| 4 | aplikacja mobilna (.NET MAUI): zdarzenia z wideo, oznaczanie, „moja twarz”, profil i rodziny; powiadomienia po konfiguracji Firebase | ✔ |
| 5 | wdrożenie (Docker, HTTPS), audyt operacji, retencja nagrań | planowany |

Testy automatyczne: 88 testów integracyjnych API (na prawdziwej bazie PostgreSQL), 48 testów aplikacji
desktopowej i 21 testów logiki aplikacji mobilnej; dodatkowo scenariusze end-to-end na działającym serwerze —
także aplikacja mobilna na emulatorze Androida (26 sprawdzeń, m.in. odtwarzanie nagrania i wysyłka zdjęcia twarzy).

---

## Struktura repozytorium

```text
├── Guardian.Desktop/   aplikacja stacji (instrukcja: Guardian.Desktop/README.md)
├── Guardian.API/       serwer API + testy integracyjne (Guardian.API.Tests)
├── Guardian.APP/       aplikacja mobilna .NET MAUI (Guardian.APP.Core + testy, Guardian.APP)
├── datasets/           zbiory danych: Person&Head (detekcja), LFW (test rozpoznawania twarzy)
├── models/YOLO/        wytrenowane modele YOLO i tabela porównawcza
├── scripts/            skrypty treningu i porównań (YOLO, DeepFace, MobileNetSSD), prototypy
└── notebooks/          notatniki badawcze
```

## Uruchomienie (skrót)

1. **Baza danych:** PostgreSQL 18, rola i baza `guardian`; connection string i klucze podpisu w
   `Guardian.API/Guardian.API/appsettings.Local.json` (plik poza repozytorium).
2. **API:** `dotnet ef database update`, a potem `dotnet run --launch-profile http` w `Guardian.API/Guardian.API`.
   Dokumentacja: `http://localhost:5138/scalar/v1`.
3. **Stacja:** `pip install -r requirements.txt` i `python main.py` w `Guardian.Desktop` — kreator poprowadzi
   przez połączenie z serwerem i sparowanie komputera.
4. **Testy:** `dotnet test` w `Guardian.API` (wymaga bazy `guardian_test`) oraz `python -m pytest tests`
   w `Guardian.Desktop`.
