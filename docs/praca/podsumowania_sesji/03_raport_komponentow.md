# Podsumowanie sesji: raport komponentów ChokePoint (Portal 1) w formacie Word

## 1. Temat i cel

Sesja polegała tylko na przygotowaniu ładnie sformatowanej wersji Word gotowego raportu `KOMPONENTY_RAPORT.md`. Nie prowadzono w niej prac nad samym systemem Guardian ani nad benchmarkiem.

## 2. Co zostało zrobione

- Źródło: `scripts/Benchmark_ChokePoint/results/komponenty_2026-11-16_2154/p1/KOMPONENTY_RAPORT.md` oraz wykresy `charts/K1_modele_twarzy.png`, `charts/K2_yolo.png`, `charts/K3_wplyw_wyciecia.png`.
- Wynik: `KOMPONENTY_RAPORT.docx` w tym samym folderze.
- Skrypt `build.js` (Node.js) czyta raport w Markdown (nagłówki, tabele, obrazy, listy, pogrubienia) i tworzy z niego plik .docx. Leży w katalogu tymczasowym sesji i nie jest w repozytorium.
- Nie zmieniono żadnego kodu systemu Guardian.

## 3. Decyzje (dotyczą tylko formatowania)

- Układ poziomy A4, bo tabele mają do 14 kolumn.
- Najlepsza wartość w każdej kolumnie ma zielone tło. Dla EER, FAR, ms, fałszywych głów i przesunięcia oczu lepsza jest wartość niższa. Kolumn „najl. próg”, „Δ” i „czytelne” nie wyróżniono.
- Wiersz „wzorcowy (GT)” ma żółte tło jako punkt odniesienia i nie bierze udziału w wyborze najlepszego wyniku.
- Odchylenie „±” zapisano mniejszą, szarą czcionką.
- Każda sekcja zaczyna się od nowej strony.

## 4. Wyniki (przepisane z raportu, nie zostały policzone w tej sesji)

Warunki: 900 próbek testowych, 25 osób w galerii, 3 przebiegi z różnymi losowaniami domowników. Rejestracja zawsze w dzień. Ramka wzorcowa skalibrowana na desktop/best, n = 249.

### Modele twarzy, dzień

- Najlepszy rank-1: SFace, 94,9 ± 2,0%, 19 ms/twarz.
- Najlepsza weryfikacja: VGG-Face, AUC 0,982, EER 6,9%, TAR@FAR1% 81,6%, 48 ms/twarz.
- Najlepsze accuracy przy progu aplikacji: Facenet512, 79,8% (FAR 16,1%).
- Najsłabsze: ArcFace (AUC 0,622) i Facenet (AUC 0,723).

### Modele twarzy, noc (symulacja)

Wszystkie wyniki mocno spadają. Najlepszy jest SFace: rank-1 46,9%, AUC 0,733.

### Próg aplikacji jest źle dobrany do kilku modeli

| Model | Bal. acc. przy progu aplikacji | Najlepsza bal. acc. (przy innym progu) | FAR przy progu aplikacji |
|---|---|---|---|
| SFace | 49,8% | 80,2% | 95,0% |
| VGG-Face | 53,0% | 87,1% | 85,4% |

### YOLO

- Dzień:
  - najlepsze F1 głowy: yolov8m, 96,7% (precyzja 98,6%, recall 94,8%, 12 ms/klatkę);
  - najwyższy recall: yolo26m, 95,8%, ale 0,162 fałszywej głowy na klatkę;
  - yolov8n: najszybszy (~9 ms/klatkę), ale recall tylko 73,4%.
- Noc: recall głowy spada do 1,6–18%.

### Wpływ wycinka YOLO (model Facenet512, dzień)

- Rank-1 na czytelnych próbkach jest wyższy niż na wycinku wzorcowym (+0,7 do +8,5 pp).
- Gdy liczyć wszystkie próbki, a niewykryte głowy jako błąd, rank-1 spada do 69,7–82,8%.

## 5. Technologie

- Wspomniane w raporcie: modele twarzy SFace, VGG-Face, Facenet512, GhostFaceNet, ArcFace, Facenet; detektory yolov8n, yolov8m, yolo26s, yolo26m; zbiór danych ChokePoint.
- Do konwersji: biblioteki npm `docx` i `image-size@1`.
- Wersje pozostałych narzędzi: brak danych.

## 6. Problemy i ograniczenia

- Na komputerze nie ma Worda ani LibreOffice, więc nie dało się zobaczyć wyrenderowanego dokumentu.
- Walidator XSD nie zadziałał na Windowsie (zbyt długie ścieżki do schematów).
- Poprawność sprawdzono tylko na poziomie budowy pliku: 6 tabel i 3 obrazy są na miejscu.

## 7. Co zostało otwarte

- Wyglądu dokumentu nikt jeszcze nie sprawdził.
- Skrypt `build.js` nie jest przeniesiony do repozytorium.
- Nie powstały wersje Word dla innych portali.

## 8. Źródła i literatura

Brak danych.

## 9. Rozdziały pracy

- „Testy i wyniki”: tabele modeli twarzy i YOLO, wpływ wycinka, porównanie dnia i nocy.
- „Wnioski”: źle dobrany próg aplikacji, spadek wyników w nocy, kompromis między szybkością a recall w YOLO.

## Pytania dodatkowe

**a) Wybrane parametry i progi**

W tej sesji nic nie wybierano. Raport opisuje ramkę wzorcową: szerokość 3,18×, wysokość 4,37× rozstawu oczu, środek 0,35× poniżej oczu. Wartości progu aplikacji: brak danych.

**b) Sprzęt i warunki pomiaru**

Brak danych o CPU/GPU, rozdzielczości i FPS. W raporcie są tylko czasy: ms na twarz i ms na klatkę.

**c) Rysunki i tabele do pracy**

- K1 (`K1_modele_twarzy.png`): porównanie modeli twarzy.
- K2 (`K2_yolo.png`): porównanie wariantów YOLO.
- K3 (`K3_wplyw_wyciecia.png`): wpływ wycinka YOLO na rozpoznawanie.
- Tabele z sekcji 1–3 raportu, każda w wariancie dzień i noc.

**d) Mocne i słabe strony (na podstawie liczb z raportu)**

- Mocne strony:
  - w dzień rank-1 sięga ~95% (SFace), a weryfikacja AUC ~0,98 (VGG-Face);
  - YOLO wykrywa głowy z precyzją ok. 85–99,7%;
  - wycinek YOLO nie pogarsza rozpoznawania czytelnych próbek.
- Słabe strony:
  - w nocy wyniki bardzo spadają;
  - przy progu aplikacji niektóre modele przyjmują większość obcych (FAR 85–100%);
  - ArcFace i Facenet działają tu słabo.
