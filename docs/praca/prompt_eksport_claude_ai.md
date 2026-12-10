Przenoszę pisanie pracy inżynierskiej do innego narzędzia (Claude Code z dostępem do repozytorium projektu Guardian). Tamten asystent NIE widzi tej rozmowy ani innych czatów w tym projekcie. Przygotuj dla niego kompletny eksport wiedzy z tego czatu (i z plików projektu, jeśli je widzisz), tak żeby mógł pisać pracę bez pytania o rzeczy, które już tu ustaliliśmy.

ZASADY
- Konkrety zamiast ogólników: liczby, nazwy, decyzje, uzasadnienia.
- Niczego nie wymyślaj. Czego nie ustaliliśmy, oznacz „nie ustalono”, a niepewne rzeczy [?].
- Fragmenty tekstu pracy, które tu powstały, wklej DOSŁOWNIE.
- Odpowiedz w Markdown. Jeśli się nie zmieścisz, dziel na części (CZĘŚĆ 1/N) i czekaj, aż napiszę „dalej”.

CZĘŚĆ I. EKSPORT

1. Metryka pracy: tytuł (PL i EN), uczelnia i wydział, kierunek, rodzaj studiów, promotor, terminy (oddanie, obrona, konsultacje), wymagana objętość, język.
2. Ustalenia z promotorem i wymagania formalne: wszystko, co promotor powiedział lub zasugerował, zaakceptował albo odrzucił.
3. Historia spisu treści: kolejne wersje i powody zmian. Czy promotor zaakceptował obecną wersję?
4. Rozdział po rozdziale (dla każdego podrozdziału obecnego spisu treści):
   - treść i główna teza,
   - planowane rysunki, tabele, diagramy i listingi,
   - źródła do cytowania,
   - stan (napisany / szkic / plan / nic),
   - uwagi.
5. Gotowe fragmenty tekstu, dosłownie, z oznaczeniem rozdziału i statusu (ostateczny / roboczy).
6. System: kluczowe decyzje projektowe i ich uzasadnienia, które mają trafić do pracy.
7. Wyniki liczbowe, które tu padły, ze źródłem (plik, notatnik, benchmark).
8. Bibliografia: wszystkie omawiane źródła, z pełnymi danymi bibliograficznymi, jeśli są.
9. Styl i konwencje: forma wypowiedzi, terminologia (PL/EN), nazwy własne, podpisy rysunków i tabel.
10. Otwarte kwestie i TODO.
11. Wszystko inne, co powinien wiedzieć nowy asystent.

CZĘŚĆ II. KONKRETNE PYTANIA
Odpowiedz na każde pytanie, numerując odpowiedzi. Jeśli w czacie nie ma odpowiedzi, napisz „nie ustalono”.

A. Metryka
1. Dokładny tytuł pracy (PL i EN) i promotor.
2. Kierunek, nr albumu, rodzaj studiów, termin oddania.
3. Wymagana lub ustalona liczba stron.

B. Zgodność spisu treści z szablonem WEAiI Politechniki Opolskiej
4. Szablon wymaga, żeby rozdział 1 był „Wprowadzeniem” (z przeglądem literatury), a rozdział 2 „Celem i zakresem pracy”. W obecnym spisie jest „1. Wstęp” z podrozdziałami 1.1 Cel i 1.2 Zakres. Czy to było omawiane lub uzgodnione z promotorem?
5. W numeracji brakuje 5.3 i 7.1, a w rozdziale 8 jest nienumerowany punkt „wyniki badań”. Co miało tam być? Czy 5.3 to fine-tuning YOLO na noc?
6. W jakim formacie ma powstać praca (Word na szablonie, LaTeX, inny)?

C. Zakres i treść
7. Rozdział 3 (przegląd rozwiązań): które systemy komercyjne i open source mają być porównane? Czy były już zebrane źródła?
8. Czy promotor wskazał konkretne źródła lub minimalną liczbę pozycji w bibliografii?
9. Co ustalono o opisie aplikacji mobilnej (.NET MAUI: MVVM, wideo, „Moja twarz”)?
10. Czy praca jest indywidualna? Czy jakaś część systemu (API, aplikacja mobilna) należy do innej osoby? Co ma się znaleźć w „Wkładzie własnym autora”?

D. Badania
11. Co ustalono o teście obciążenia (1, 2, 4 i 8 kamer) i o porównaniu z ONNX: protokół, wyniki, czy zostały wykonane?
12. Jaki ma być protokół badania całego systemu (detektor × model twarzy, rozdział 7.5)?
13. Czy w pracy mają być porównane wszystkie modele nocne (yolo26m, yolov8m, yolo26s, yolov8n -night), czy tylko jeden?
14. Czy planowano test na prawdziwej kamerze IR albo nagraniach nocnych?
15. Jakie są główne wnioski z badań, które praca ma pokazać (teza pracy)?

E. Styl
16. Ustalona forma wypowiedzi (bezosobowa?), system cytowania i kolejność bibliografii.
17. Od którego rozdziału planowano zacząć pisanie? Czy są terminy pośrednie u promotora?
