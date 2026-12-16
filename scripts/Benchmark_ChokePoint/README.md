# Benchmark pipeline'u Guardian na zbiorze ChokePoint

Benchmark porównuje **wszystkie kombinacje modeli YOLO × modeli rozpoznawania twarzy** dostępnych
w Guardian.Desktop w dwóch osobnych scenariuszach, uruchamianych jedną komendą:

1. **dzień** — oryginalne klatki ChokePoint,
2. **noc** — te same klatki przerobione w Pythonie na obraz z kamery nocnej (`night.py`).

Każdy scenariusz jest powtarzany **3 razy** (inne ziarno losowania) i raportowany jako średnia ± odchylenie standardowe.
Analiza idzie w tempie aplikacji: `ANALYSIS_MAX_FPS` = 10 kl./s (co 3. klatka z nagrania 30 kl./s), bez dodatkowego przerzedzania.

Testy są liczone w dwóch **scenariuszach** (osobne raporty + zestawienie):

| Scenariusz | Dane | Co pokazuje |
|---|---|---|
| `p1` | P1E S1–S4 | wnętrze, stałe sztuczne oświetlenie |
| `p2` | P2E S1–S4 | portal 2: światło z zewnątrz, zmienne warunki, inne tło; nagrany miesiąc po p1 |

> Sesja tłumu P2E_S5 nie ma ground truth (nie wiadomo, kto jest kim), więc nie da się z niej policzyć TAR/FAR ani F1. Scenariusz tłumu jest pominięty.

Dodatkowo:
- **`load_test.py`** — test obciążenia: 1, 2, 4 i 8 kamer naraz na jednym komputerze,
- **`visualize.py`** — ilustracje do prezentacji: ramki YOLO, wycinek twarzy, embedding,
- **`estimate.py`** — szacuje czas wszystkich testów na tym komputerze (kilka minut pomiaru),
- **`component_benchmark.py`** — statystyki komponentów osobno: sam model twarzy (wycinek z ground truth, bez YOLO), samo YOLO i wpływ wycięcia YOLO na rozpoznawanie,
- **`onnx_benchmark.py`** — benchmark czasowy: modele YOLO i DeepFace w wersji bazowej vs po eksporcie do ONNX (CPU i GPU).

Kod nie zmienia niczego w Guardian.Desktop. Importuje klasy aplikacji (`YoloDetector`, `FaceEmbedder`,
`FaceMatcher`, `MonitoringPipeline`, `IncidentEventTracker`, `generate_variants`) i bierze z niej progi
oraz profil czułości, więc mierzy dokładnie to, co działa na stacji.

## 1. Wymagania

Środowisko Pythona, w którym działa Guardian.Desktop (`pip install -r Guardian.Desktop/requirements.txt`), plus:

```powershell
pip install -r scripts\Benchmark_ChokePoint\requirements-benchmark.txt
```

Na GPU: PyTorch z CUDA (YOLO) i TensorFlow widzący kartę (DeepFace). Skrypt ustawia
`TF_FORCE_GPU_ALLOW_GROWTH=true`, żeby TensorFlow nie zajął całej pamięci karty potrzebnej YOLO.

## 2. Dane

ChokePoint: P1E_S1–S4 i P2E_S1–S4 (wejście, kamery C1–C3) + ground truth. Scenariusz bez danych jest pomijany.
Kamery P2E mają po dwa nagrania (`P2E_S1_C1.1`, `P2E_S1_C1.2`, każde z własnym `P2E_S1_C1.1.xml`); są traktowane jako osobne sekwencje.

```
datasets\ChokePoint\
  groundtruth\P1E_S1_C1.xml ...      (pliki pozostałych portali są ignorowane)
  P1E_S1_C1\00000000.jpg ...         (foldery kamer mogą też leżeć w P1E_S1\)
  ...
  P1E_S4_C3\
```

Sprawdzenie danych:

```powershell
cd "C:\Users\Dawid\Desktop\studia\praca inzynierska\real-time-alaysis-research\scripts\Benchmark_ChokePoint"
python check_dataset.py --preview
```

Na końcu musi być `WYNIK: OK`. Plik `preview_day_night.jpg` pokazuje klatkę dzienną z oczami z ground truth (zielone kropki) i tę samą klatkę po symulacji nocy.

## 3. Uruchomienie

Wszystkie komendy uruchamiasz z folderu `scripts\Benchmark_ChokePoint`.

**Krok 1. Ile to potrwa na tym komputerze?**
```powershell
python estimate.py
```
Mierzy każdy model na 30 klatkach i wypisuje tabelę czasów dla scenariuszy p1 i p2 (z modelami twarzy z aplikacji i z czterema dodatkowymi) oraz dla testu obciążenia. Przy pierwszym uruchomieniu DeepFace pobiera wagi modeli.

**Krok 2. Uruchomienie wybranych testów.**

| Komenda | Co robi |
|---|---|
| `python run_benchmark.py --quick` | test działania (`yolo26s` i `yolo26s-night`, 1 przebieg, kilka przejść) |
| `python run_benchmark.py --scenarios p1` | jeden scenariusz: 8 YOLO (4 bazowe + 4 nocne) × SFace (model aplikacji) |
| `python run_benchmark.py --yolo all` | wszystkie modele YOLO (`--list-models` pokazuje listę) zamiast domyślnych 8 |
| `python run_benchmark.py --scenarios p1 p2 --extra-face-models` | oba scenariusze, z Facenet512, Facenet, ArcFace, VGG-Face i GhostFaceNet |
| `python run_benchmark.py --yolo desktop/yolo26s yolov8n yolo26s` | tylko wybrane modele YOLO (krócej) |
| `python run_benchmark.py --resume results\<folder>` | dokończenie przerwanego benchmarku |
| `python run_benchmark.py --report-only results\<folder>` | ponowne przeliczenie raportów i wykresów |
| `python load_test.py` | obciążenie: 1/2/4/8 kamer, model aplikacji (`APP_YOLO`, np. `yolo26m-night`) w dzień i w nocy |
| `python load_test.py --night-yolo yolov8m-night` | osobny model dla klatek nocnych (`brak` = w nocy ten sam model co w dzień) |
| `python load_test.py --engine onnx-gpu` | obciążenie, część 2: to samo, ale YOLO i SFace w ONNX Runtime w całości na GPU, z porównaniem do części 1 |
| `python load_test.py --yolo yolov8n --face-models Facenet` | obciążenie dla innej kombinacji |
| `python visualize.py --scenario p2` | screenshoty do prezentacji |
| `python onnx_benchmark.py` | czas: wersje bazowe vs ONNX (ok. 10–20 min) |
| `python component_benchmark.py` | statystyki komponentów (YOLO osobno, model twarzy osobno) |
| `python component_benchmark.py --levels face --extra-face-models` | tylko modele twarzy, wszystkie 6 |
| `python run_all.py` | wszystko po kolei, z logiem w `results\` |

Przydatne opcje: `--conditions night` (jeden scenariusz oświetlenia), `--repeats 1`, `--no-augmentation`.

**CPU vs GPU.** `--device cpu` (w `estimate.py`, `load_test.py`, `run_benchmark.py`) ukrywa kartę graficzną. Jakość (F1, TAR, FAR) jest na CPU i GPU taka sama, więc na CPU warto mierzyć tylko szybkość:
```powershell
python estimate.py --device cpu                                  # czasy modeli na CPU
python load_test.py --device cpu --yolo yolo26s yolov8m          # ile kamer obsłuży komputer bez GPU
```

> **Preselekcja YOLO** (domyślnie): `yolo26m` (najlepsze AP głowy), `yolov8m` (najlepsze mAP i recall), `yolo26s`
> (najlepszy kompromis; te same pliki są w `Guardian.Desktop/models/` jako `desktop/yolo26m`, `desktop/yolov8m`, `desktop/yolo26s`, `desktop/yolov8n` — 4 modele aplikacji; domyślny `desktop/yolo26m`) i `yolov8n` (najszybszy).
> Pozostałe (yolo11m, yolov10m, yolo11s, yolov10s) są zdominowane w `models/YOLO/comperason/tabela_zbiorcza.csv`:
> mają gorszą jakość przy tej samej lub mniejszej szybkości.

### Modele po fine-tuningu nocnym

Wersje `yolo26m-night`, `yolov8m-night`, `yolo26s-night` i `yolov8n-night` (`models/YOLO/<model>-night_*`) są w domyślnym
zestawie (`BASE_YOLO`, `NIGHT_YOLO` i `PRESELECTED_YOLO` w `bench_config.py`).

- **Benchmark jakości, komponenty, szacowanie, ONNX:** 8 modeli, każdy osobno. Jakość i komponenty liczą dzień i noc,
  a raport ma tabelę „Efekt fine-tuningu nocnego” (bazowy → `-night`). W tych dwóch testach galeria powstaje
  z wycinków ocenianego modelu, więc wiersz `-night` odpowiada aplikacji (jeden model przez całą dobę).
  YOLO liczy się dwa razy dłużej niż przy 4 modelach; tylko bazowe: `--yolo yolo26m yolov8m yolo26s yolov8n`.
- **Test obciążenia i ilustracje:** jeden model przez całą dobę, jak w aplikacji (`APP_YOLO` w `bench_config.py` = najnowsza
  wersja `-night` modelu domyślnego). Starsze wyniki (do 1.12.2026) używały pary: model dzienny + model nocny. Parę można
  nadal ustawić przez `--yolo <model bazowy> --night-yolo auto | <nazwa>`, a w NB04 i NB06 przez `YOLO`/`YOLO_NAME` i `NIGHT_YOLO`.

## 3a. Notatniki Jupyter (uruchamianie kawałkami)

Te same kroki co skrypty z tabeli wyżej, podzielone na komórki. Logika jest w modułach `.py` (notatnik je importuje),
więc notatnik i CLI liczą dokładnie to samo. Otwórz notatnik z folderu `scripts\Benchmark_ChokePoint`.

| Notatnik | Odpowiednik | Kawałki |
|---|---|---|
| `NB01_Dane_i_szacowanie.ipynb` | `check_dataset.py --preview`, `estimate.py` | dane → podgląd dzień/noc → czas YOLO → czas DeepFace → szacunek |
| `NB02_Benchmark_jakosci.ipynb` | `run_benchmark.py` | `run_part("p1", 1, yolo="yolov8n")` = jeden scenariusz × przebieg × YOLO; raport z niepełnych danych |
| `NB03_Statystyki_komponentow.ipynb` | `component_benchmark.py` | kalibracja → poziom 1 (twarze) → poziomy 2–3 (YOLO, wycięcie) → raport |
| `NB04_Test_obciazenia.ipynb` | `load_test.py` | cache nocy → `run_load(...)` dla wybranych warunków / przebiegów / liczby kamer → raport |
| `NB04b_Test_obciazenia_ONNX_GPU.ipynb` | `load_test.py --engine onnx-gpu` | kontrola ONNX → test z ustawieniami części 1 → porównanie PyTorch / ONNX |
| `NB05_ONNX.ipynb` | `onnx_benchmark.py` | YOLO model po modelu → DeepFace → raport |
| `NB06_Ilustracje.ipynb` | `visualize.py` | galeria → wybór klatek → panele pokazane w notatniku |

Każda część zapisuje wyniki od razu (pliki `.done` jak w CLI), więc po przerwaniu wystarczy uruchomić komórkę ponownie;
po restarcie kernela ustaw `RESUME_DIR` / `OUT_DIR` w komórce konfiguracji. Notatniki są generowane przez
`notebooks_src/build_notebooks.py` — zmiany wprowadzaj tam i uruchom `python notebooks_src\build_notebooks.py <notatnik.ipynb>`. Bez nazwy pliku generowane są wszystkie notatniki, co **kasuje zapisane w nich wyniki**.

Modele po fine-tuningu nocnym są już w domyślnej liście `YOLO` (NB01–NB03, NB05) i jako `APP_YOLO` (NB04, NB06).

## 4. Protokół

- **Domownicy i obcy.** Spośród osób obecnych w sesji rejestracji i w sesjach testowych danego scenariusza losowanych jest 10 „domowników”, a pozostali to „obcy”. Losowanie zmienia się w każdym przebiegu.
- **Rejestracja (galeria).** Dla każdego domownika brane są 6 zdjęć z sesji S1 danego portalu, wybrane według największego rozstawu oczu, czyli twarz najbliżej i najbardziej na wprost. Każde zdjęcie przechodzi tę samą ścieżkę co `FaceService.extract_face`: YOLO, potem największa głowa, wycinek z marginesem, 7 wariantów augmentacji i embeddingi. **Rejestracja jest zawsze w dzień**, bo w praktyce zdjęcia domowników robi się telefonem.
- **Testy.** Sesje S2–S4, wszystkie 3 kamery.
- **Przejście osoby.** Ciągła seria klatek z ground truth danej osoby, z przerwą maksymalnie 1 s. Każde przejście to jedno zdarzenie.
- **Przetwarzanie klatki.** Najpierw `YoloDetector.detect`, potem `MonitoringPipeline._recognize_faces` (min. 60 px, maks. 5 twarzy), na końcu `group_subjects` i `compute_verdict`.
- **Decyzja dla przejścia.** Klatki trafiają do `IncidentEventTracker` z profilem czułości 3, a ten zwraca alarm albo brak alarmu. Tracker przejścia widzi tylko sylwetkę i głowę tej osoby, więc gdy w kadrze jest kilka osób, każda jest oceniana osobno. Klatka z kilkoma osobami jest liczona raz.
- **Fałszywa głowa.** Ramka „head”, w której nie ma oczu żadnej osoby z ground truth.
- **Detekcja ruchu.** Jest pominięta, bo zakładamy, że przejście przez bramkę zawsze ją wywołuje. YOLO działa na każdej analizowanej klatce.
- **Wykrycie głowy.** Ground truth ChokePoint ma tylko pozycje oczu. Głowę uznajemy za wykrytą, gdy ramka „head” z YOLO zawiera środek oczu. To samo kryterium działa dla ramki „person”.
- **Klatki puste.** Pierwsze 100 klatek sekwencji nie zawiera ludzi. Losowe 10 z nich na sekwencję służy do pomiaru fałszywych detekcji.

### Symulacja nocy (`night.py`, parametry w `NightParams`)
1. mało światła: jasność × 0,20 i gamma 1,3,
2. obraz monochromatyczny (tryb IR),
3. szum Poissona (mało fotonów) + szum odczytu,
4. automatyczne wzmocnienie kamery (AGC) do średniej jasności 0,30, maks. ×4. Podbija obraz razem z szumem,
5. rozmycie Gaussa 3×3,
6. JPEG q = 45.

Szum jest deterministyczny dla ziarna przebiegu i klatki. Podgląd: `podglad_dzien_noc.jpg` albo `python night.py <klatka.jpg>`.
Siłę „nocy” zmieniasz w `NightParams`; zmiana `brightness` i `agc_max_gain` daje noc jaśniejszą lub ciemniejszą.

## 5. Zbierane metryki

**Detekcja (YOLO).** Liczone dla każdego modelu i warunków:
- recall głowy i recall osoby,
- odsetek głów, które trafią do DeepFace (wykryte i ≥ 60 px),
- fałszywe głowy na klatkę,
- fałszywe detekcje na pustej klatce,
- czas YOLO w ms (średni i p95).

**Rozpoznawanie twarzy, klatka po klatce.** Liczone dla każdej kombinacji:
- TAR od końca do końca: domownik poprawnie rozpoznany, licząc też klatki z niewykrytą głową,
- TAR, FRR i błędna identyfikacja wśród czytelnych twarzy,
- FAR: obcy uznany za domownika,
- odsetek twarzy nieczytelnych,
- krzywa ROC zbioru otwartego (DIR vs FAR przy zmiennym progu), a z niej EER, AUC i DIR przy FAR ≤ 1%. Te miary nie zależą od progu aplikacji,
- czas embeddingu na twarz i FPS całego pipeline'u.

**Zdarzenia, czyli decyzja systemu.** Liczone dla każdej kombinacji:
- **F1 alarmów** (główne kryterium rankingu). Pozytyw = alarm: obcy z alarmem to TP, domownik z alarmem to FP (fałszywy alarm),
- odsetek wykrytych obcych, fałszywe alarmy u domowników, precyzja, dokładność zrównoważona,
- odsetek przejść domowników, w których domownik został rozpoznany, i średni czas do pierwszego rozpoznania,
- liczba alarmów „osoba bez twarzy”.

## 5a. Test obciążenia (`load_test.py`)

- **Kamery.** Każda symulowana kamera odtwarza inną sekwencję w czasie rzeczywistym (30 kl./s).
- **Odwzorowanie `CameraWorker`.** Wątek przechwytywania trzyma najnowszą klatkę, a wątek analizy woła `MonitoringPipeline.analyze` (z detektorem ruchu) i ogranicza się do 10 kl./s.
- **Wspólne zasoby.** Wszystkie kamery dzielą jeden pipeline, a YOLO i DeepFace jedną blokadę, tak jak w `bootstrap.py`.
- **Klatki nocne** są generowane raz do `cache\night\` (ok. 2 GB), żeby symulacja nie obciążała procesora w trakcie pomiaru.
- **Metryki:**
  - kl./s na kamerę (cel: 10) i najwolniejsza kamera,
  - łączna przepustowość,
  - pominięte klatki,
  - czas analizy p95 (z czekaniem na blokadę),
  - CPU, RAM i GPU (`pip install psutil pynvml`),
  - F1 alarmów i czas do rozpoznania domownika, liczone z klatek, które serwer zdążył przeanalizować.
- **Raport:** `results\load_<data>\LOAD_RAPORT.md`. Pokazuje, przy ilu kamerach serwer utrzymuje pełne tempo.

### Część 2: ONNX na GPU (`--engine onnx-gpu`, `onnx_gpu.py`)

Ten sam test, ale YOLO i SFace działają w ONNX Runtime na karcie (CUDA). W części 1, tak jak w aplikacji, YOLO działa
w PyTorch na karcie, a SFace przez OpenCV na procesorze.

- **Ustawienia** pochodzą z ukończonej części 1 (`--like results\load_<data>`, domyślnie najnowszej), więc oba testy
  różnią się tylko silnikiem. Wynikiem jest folder `results\load_<data>_onnx_gpu` z raportem `LOAD_RAPORT.md`
  i porównaniem `POROWNANIE_PYTORCH_ONNX.md`. Folder części 1 się nie zmienia.
- **W całości na GPU:** sesje mają wyłączone przejście na procesor, więc gdy jakaś operacja sieci nie działa na karcie, test kończy się błędem.
  Odczyt klatek, detekcja ruchu, skalowanie obrazu i wycinanie twarzy pozostają na procesorze w obu częściach.
- **Opset 20:** przy domyślnym opsecie 22 operacje `MaxPool` z YOLO działały na procesorze, mimo że Ultralytics wypisywało
  `CUDAExecutionProvider`. `onnx_benchmark.py` (NB05) nadal używa domyślnego eksportu, więc jego wariant „ONNX GPU” nie jest w całości na karcie.
- **Uczciwe porównanie YOLO:** eksport ma ten sam rozmiar wejścia co PyTorch dla klatek 800×600 (608×800 lub 480×640).
  Dla kamery o innych proporcjach obrazu potrzebny jest inny eksport.
- **Kontrola pakietu:** przed testem sprawdzane są sumy kontrolne plików `onnxruntime-gpu`. Ultralytics potrafiło samo doinstalować
  `onnxruntime` i nadpisać te pliki; `bench_config.py` wyłącza to przez `YOLO_AUTOINSTALL=false`.

## 5b. Ilustracje (`visualize.py`)

Wyniki trafiają do `results\screenshots\<scenariusz>_<yolo>_<model>\`. Dla każdego przykładu (domownik i obcy, dzień i noc) powstają:
- `*_1_detekcja.png`: ramki osoby i głowy z pewnością oraz werdyktem,
- `*_2_wycinek.png`: wycinek, który trafia do DeepFace,
- `*_3_embedding.png`: embedding jako mapa, odległości do domowników z progiem i miniatura z galerii,
- `*_panel.png`: wszystko na jednym slajdzie.

Konkretną klatkę wybierzesz przez `--sequence P1E_S3_C2 --frame 1520`.

## 5c. Benchmark czasowy ONNX (`onnx_benchmark.py`)

Eksportuje modele do ONNX (do `cache\onnx\`, folder `models\` się nie zmienia) i mierzy ten sam zestaw klatek i wycinków twarzy w każdej wersji:

| Komponent | Wersja bazowa (jak w aplikacji) | Wersje ONNX |
|---|---|---|
| YOLO (4 bazowe + 4 nocne) | PyTorch `.pt` na GPU, oraz `.pt` na CPU | ONNX Runtime na GPU (CUDA) i CPU; `--fp16` dodaje ONNX FP16 na GPU |
| SFace (model aplikacji) | OpenCV DNN na CPU (ten sam plik `.onnx`, bez eksportu) | ONNX Runtime na CPU i GPU |
| DeepFace Keras (`--face-models Facenet512 ...`) | TensorFlow/Keras na CPU (TensorFlow na Windows nie używa GPU) | ONNX Runtime na CPU i GPU |

Instalacja (jednorazowo):
```powershell
pip install onnx onnxruntime-gpu
pip install tf2onnx --no-deps        # --no-deps, żeby nie cofnąć protobuf używanego przez TensorFlow
```
Nie instaluj jednocześnie `onnxruntime` i `onnxruntime-gpu`. Bez `onnxruntime-gpu` warianty GPU są pomijane (z komunikatem), zamiast po cichu liczyć na CPU.

Komendy:
```powershell
python onnx_benchmark.py                                   # 8 YOLO + SFace, 200 klatek × 3 powtórzenia
python onnx_benchmark.py --face-models SFace Facenet512 Facenet ArcFace VGG-Face GhostFaceNet --fp16
python onnx_benchmark.py --report-only results\onnx_<data>
```

Dla modeli twarzy podmieniany jest tylko `forward` modelu; przygotowanie obrazu robi dalej DeepFace, więc porównanie dotyczy wyłącznie silnika obliczeń.
Raport `results\onnx_<data>\ONNX_RAPORT.md` zawiera:
- czas na klatkę / twarz (średnia ± odch., p95) i czas samego modelu,
- przyspieszenie względem wersji bazowej (×),
- **zgodność wyników**: dla YOLO odsetek ramek z odpowiednikiem (IoU ≥ 0,5) i średnie IoU, dla DeepFace podobieństwo kosinusowe embeddingów ONNX do Keras (1,0 = identyczne, więc jakość rozpoznawania się nie zmienia),
- szacunek całego pipeline'u (YOLO + twarze na klatkę × embedding): FPS i liczba kamer przy 10 kl./s, dla wersji z aplikacji i najszybszej,
- wykresy `charts\O_yolo_ms.png`, `charts\O_deepface_ms.png`.

## 5d. Statystyki komponentów (`component_benchmark.py`)

W benchmarku całego systemu wynik DeepFace zależy od tego, jak YOLO wycięło twarz. Ten skrypt rozdziela to na trzy poziomy:

1. **Sam model twarzy.** Wycinek wzorcowy jest liczony z ground truth (oczy): środek oczu przesunięty w dół, rozmiar to stała × rozstaw oczu. Stałe są kalibrowane (mediana) na ramkach domyślnego YOLO, potem idzie ten sam `crop_box` z marginesem co w aplikacji. Każdy model dostaje identyczne piksele.
   Metryki:
   - rank-1,
   - AUC, EER i d′ weryfikacji 1:1,
   - TAR przy FAR 1% i 0,1%,
   - DIR przy FAR 1%,
   - accuracy i zbalansowana accuracy przy progu aplikacji, FAR,
   - najlepsza zbalansowana accuracy przy dowolnym progu i ten próg,
   - ms na twarz.
2. **Samo YOLO.** Metryki:
   - precyzja, recall i F1 głowy, recall osoby,
   - odsetek czytelnych twarzy,
   - fałszywe głowy na klatkę i fałszywe detekcje na pustych klatkach,
   - IoU ramki z ramką wzorcową, przesunięcie oczu od środka ramki,
   - ms na klatkę,
   - obok metryki z treningu (`tabela_zbiorcza.csv`).
3. **Wpływ wycięcia.** Jeden model twarzy (`--ref-face-model`, domyślnie model aplikacji — SFace) na wycinkach z każdego YOLO (galeria też z YOLO, jak w aplikacji) vs na wycinku wzorcowym. Kolumny Δ rank-1 i Δ AUC pokazują stratę przez wycięcie.

Próbki: z każdego przejścia osoby 4 klatki (`--frames-per-pass`). Embeddingi liczone są raz, a 3 przebiegi to 3 losowania domowników (średnia ± odch.). Szum nocy ma stałe ziarno.
Wyniki: `results\komponenty_<data>\<scenariusz>\KOMPONENTY_RAPORT.md`, `tables\face_summary.csv`, `yolo_summary.csv`, `crop_summary.csv`, wykresy `charts\K1–K3`.

## 6. Wyniki

`results\<data_godzina>\<scenariusz>\` + `PORÓWNANIE_SCENARIUSZY.md` w folderze nadrzędnym:

| Plik | Zawartość |
|---|---|
| `RAPORT.md` | raport z rankingiem dla dnia i nocy, tabelą detekcji i wszystkimi wykresami |
| `tables\ranking_day.csv`, `ranking_night.csv` | ranking kombinacji, średnia i odchylenie dla każdej metryki |
| `tables\combo_runs.csv`, `detection_runs.csv` | wyniki każdego z 3 przebiegów osobno |
| `charts\*.png` | wykresy, opisane niżej |
| `raw\*.csv` | surowe dane per klatka i per przejście, do własnych analiz |
| `meta.json` | parametry, ziarna, progi i sprzęt (do opisu w pracy) |

Wykresy w `charts\`:
- heatmapy YOLO × model twarzy: F1 alarmów, TAR i fałszywe alarmy, osobno dla dnia i nocy,
- F1 dzień vs noc,
- recall głowy,
- odsetek głów czytelnych,
- FPS,
- jakość vs szybkość,
- spadek jakości w nocy,
- krzywe ROC,
- histogramy odległości (domownik vs obcy) z zaznaczonym progiem aplikacji.

## 7. Pliki

| Plik | Rola |
|---|---|
| `run_benchmark.py` | punkt wejścia (CLI) |
| `bench_config.py` | ścieżki i parametry protokołu; progi i czułość są czytane z aplikacji |
| `chokepoint.py` | odczyt sekwencji, ground truth i przejść osób |
| `night.py` | symulacja nocy |
| `runner.py` | pętla benchmarku i zapis surowych wyników |
| `metrics.py` | liczenie metryk |
| `report.py` | tabele, wykresy i `RAPORT.md` |
| `check_dataset.py` | kontrola danych (per scenariusz) |
| `estimate.py` | szacowanie czasu na tym komputerze |
| `load_test.py`, `load_report.py` | test obciążenia i jego raport |
| `onnx_gpu.py` | YOLO i SFace w ONNX Runtime na GPU (część 2 testu obciążenia) |
| `visualize.py` | ilustracje do prezentacji |
| `run_all.py` | wszystko po kolei |
| `onnx_benchmark.py` | benchmark czasowy ONNX |
| `component_benchmark.py` | statystyki komponentów |

## Postęp w konsoli (`progress.py`)

Każda dłuższa pętla drukuje co ~20 s linię z godziną, licznikiem, procentem i szacowanym czasem do końca, np.
`[05:41:12]     [twarz] ArcFace dzien 120/800 (15%) · 2:01 · zostało ~11:20 · 0.99/s`.
Gdy przez 60 s nie ma postępu, pojawia się dopisek `bez postępu od N s` — wtedy jeden krok trwa długo
(np. pobieranie wag) albo skrypt się zawiesił. Test obciążenia co 20 s pokazuje liczbę klatek na każdej kamerze.

Żeby widzieć postęp w konsoli i jednocześnie zapisać log, użyj `Tee-Object` zamiast `*>`:

```powershell
python -u load_test.py 2>&1 | Tee-Object -FilePath results\log_2_obciazenie.txt
```
