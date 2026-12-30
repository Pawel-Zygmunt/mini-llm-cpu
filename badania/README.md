# Neuroplastyczna sieć kontra transformer: wszystkie testy i wyniki

Stan na 30.12.2026. Notatka zbiera wszystkie eksperymenty agenta „opus trener” (Mac mini i RTX 5090) oraz agenta „Neuro Chip” (symulacja chipa neuromorficznego).

## TL;DR

- **Przełomu nie ma.** Zoptymalizowany transformer (mini-llm-cpu) wygrywa albo remisuje na prawie każdej osi: jakość, czas treningu i energia przy tej samej jakości.
- **Impulsy (spike) nie dają przewagi.**
  - Kosztują około 0,10–0,15 BPC jakości.
  - Na tym samym sprzęcie oszczędzają energię tylko w przybliżeniu 1×.
  - Wynik „7000× mniej energii” wynika z przewagi chipa nad kartą RTX przy pojedynczych zapytaniach, a nie z impulsów.
- **Szybkie wagi Hebba (z resetem na granicy tekstu) to najlepsza nasza sieć.** Na znakach bije transformer znakowy o 0,14 BPC. Po przejściu na tokeny BPE i optymalizator Muon praktycznie zrównuje się z linią zoptymalizowanego transformera, a na długich książkach (PG-19) wygrywa minimalnie (około 0,02 BPC) w małym rozmiarze. **Nie potrafi jednak powiązać imienia z faktem.**
- **Uczenie „na bieżąco” w wagach (douczanie, sen, reguła delta) nie zapamiętuje faktów** albo psuje model.
- **Jedyne, co naprawdę działa, to pamięć „neurogeneza KV”**: każdy token zostaje nowym neuronem pamięci, a przy pytaniu pobierany jest najlepiej pasujący neuron.
  - Daje około 56% trafności dla faktów sprzed 4000+ tokenów, przy poziomie losowym 8%.
  - Nie wymaga treningu i nie psuje języka.
  - To jednak znana idea (Memorizing Transformers 2022, Unlimiformer 2023). Wyszukiwarka faktów (RAG) jest lepsza: 97%.
- **Łączenia dwóch faktów („co ma przyjaciel X?”) nie potrafi nikt**, ani transformer, ani RAG, ani nasza pamięć. To najlepszy kandydat na następny eksperyment.

## Jak pracowaliśmy (zasady wspólne dla wszystkich testów)

- **Rejestracja przed wynikiem.** Hipoteza, progi zaliczenia i warunek porzucenia trafiały do `PLAN.md` przed uruchomieniem. Każda zmiana po teście dymnym była opisana jako odstępstwo.
- **Ziarna.** Zwykle 2 ziarna (mała skala 5–10), dla Neuro Chipa 3. Wynik jednego ziarna jest oznaczany.
- **Miara tekstu.** BPC, czyli bity na znak walidacji (mniej = lepiej). Na danych TinyStoriesV2 (angielskie bajki), PG-19 (książki) i Tiny Shakespeare (Neuro Chip).
- **Model energii.** Szacunek dla sprzętu zdarzeniowego, nie pomiar: 45 nm, MAC 4,6 pJ, dodawanie (AC) 0,9 pJ. Wyjątkiem jest Neuro Chip NC1, który zmierzył energię RTX licznikiem NVML.
- **Sprzęt.** Mac mini (mała skala) i RTX 5090. Na karcie wiele sieci trenowało się w paczkach, z CUDA graph i sesjami tmux.

---

## Część A: punkt wyjścia

1. **Przegląd folderu Badania-SNN (eksperymenty 01–B73) i literatury.** Notatka: [`research/przeglad-i-kierunki.md`](research/przeglad-i-kierunki.md).
   - Wniosek: badania krążyły w kółko. Każdy ręcznie zaprojektowany mechanizm (wzrost, ciekawość, podsieci) działał na swoim zadaniu, ale prosty punkt odniesienia osiągał to samo.
   - Jedynym działającym elementem była szybka pamięć epizodyczna (B66).
2. **Konsultacja z Opus 5.6** (bez wzmianki o LLM): [pytanie](research/konsultacja-opus56-pytanie.md) i [odpowiedź](research/konsultacja-opus56-odpowiedz.md).
   - Rekomendacja: nie zaczynać od meta-uczonej reguły wzrostu, bo to zajęte pole i wysokie ryzyko.
   - Lepiej postawić węższe pytanie: kiedy zapis epizodu staje się umiejętnością.

---

## Część B: mała skala, sieć na siatce (Mac i 5090, folder `Moduly-mowy`)

**Pytanie:** czy w jednej sieci uczonej wielu zadań sama wykształca się „podsieć mowy”, jak w mózgu.

**Zadania:**
- mini-język ze zgodą liczby („the cat that the dogs see runs”);
- dodawanie modulo 10;
- przestrzeń (pozycja przeciwna);
- odwracanie sekwencji.

**Warunki:** brak kary, kara L1 (rzadkość) oraz kara „przestrzeń” (siła połączenia × odległość na siatce, czyli koszt „kabli”).

**Pomiar:** ważność neuronu = spadek po wyłączeniu go; grupa zadania = najważniejsze neurony. Do tego specyficzność (czy wyłączenie grupy psuje głównie własne zadanie), zwartość (czy grupa leży w jednym miejscu) i wyłączanie łat 3×3.

| Test | Jak | Wynik |
|---|---|---|
| Próba 1 (144 neurony, 5 ziaren) | Każde wejście trafia do wszystkich neuronów | **NIE**: koszt przestrzeni nie tworzy obszaru mowy (specyficzność 4,4 wobec 45,5 bez kary) |
| Poprawka 1 (10 ziaren, 5090) | Każda modalność ma swoje „wejście” na brzegu siatki | Osobna grupa języka powstaje, **ale już bez kary**. Koszt przestrzeni decyduje tylko o tym, GDZIE ona leży (zwartość 0,76 wobec 1,0) |
| Poprawka 2 (30 sieci) | Wspólne tokeny, jedno „ucho” i jedne „usta” | **NIE**: język korzysta ze wspólnych neuronów (specyficzność ujemna) |
| Etap skali (144 → 1024 → 10 000 neuronów, trudniejsza gramatyka) | Prawdziwe wyłączanie każdego neuronu | S1 **NIE** (brak obszaru mowy nawet przy 10k). S2 **TAK**: 6,6% aktywnych neuronów bez straty trafności |
| Test 1: nowe zadanie bez zapominania | 5000 kroków samego nowego zadania | **NIE**: sieci oszczędne zapominają WIĘCEJ (75 wobec 27 pp); powtórki starych danych usuwają zapominanie |
| Test 2: nowe słowo z 1 przykładu (szybkie wagi Hebba, Miconi) | Słowo widziane raz, potem pytanie | **TAK**: 99,9% (bez plastyczności 50%). Ale klasyczna sieć + 1 krok Adama na wektorze słowa też daje 100%. Przewaga = nauka bez gradientu, nie mniej przykładów |
| Test 3: „sen” (przepisanie szybkiej pamięci do trwałej) | Sieć sama odpytuje swoją pamięć i douczają się wektory słów | **TAK**: 99,9% na 24 słowach (bez snu 67%). Sen do wspólnych wag zapomina stare epizody |
| Test 4: rodzenie i umieranie neuronów | Wzrost 16→64, przycinanie 256→64, rotacja | Przycinanie **+3,1 pp** (TAK); wzrost dorównuje, ale za drogo (NIE); rotacja nie szkodzi |
| Test 5: impulsy LIF vs tanh | 16×16, 4 zadania | **TAK**: trafność −1,3 pp przy 4% energii (szacunek dla sprzętu zdarzeniowego) |
| Test 6: czy „łatka mowy” to tylko słownik | Te same id tokenów dla wszystkich zadań | **Słownik**: wcześniejsze łatki to obsługa słów, a nie obszar języka |

**Wniosek części B:** obszar mowy sam nie powstaje; podział pojawia się tylko wtedy, gdy wymusi go wejście. Szybkie wagi, sen i przycinanie działają na zabawkowych zadaniach. Impulsy są tanie na zadaniach zabawkowych.

---

## Część C: prawdziwy tekst, sieć złożona (5090, folder `Siec-zlozona`)

Sieci mają 3 warstwy i d=192, o ile nie podano inaczej. Transformer odniesienia ma podobną liczbę parametrów.

### Etap 1: złożenie wszystkiego, co działało (znaki, 60M znaków TinyStories)

| Wariant | BPC 60M | Energia/znak |
|---|---|---|
| tanh (klasyczna RNN) | 1,27/1,26 | 5,27 µJ |
| transformer | **1,06/1,05** | 6,87 µJ |
| LIF (impulsy) | 1,73 | 0,15 µJ |
| LIF + Hebb + kara za impulsy | 1,52/1,55 | 0,19 µJ |
| złożona (+ przycinanie 2048→1024) | 1,455/1,447 | 0,22 µJ |

Kryteria: jakość **NIE**, mało danych **NIE**, energia **TAK** (3–4% transformera), pamięć imion **NIE** (nikt nie kopiuje nowych imion). Sam Hebb nic nie dawał.

### Etap 2: przebudowa na pamięć „liniowej uwagi” (Hebb z zanikiem, reguła delta, impulsowe MLP)

- `hebb_par` **0,921/0,908**, czyli lepiej od transformera (1,064). Kryterium jakości zaliczone.
- Reguła delta była słaba od zera (polegała na stanie z wielu bajek).
- Impulsowe MLP: +0,35 BPC.
- Szybkość treningu: tylko hebb_par mieścił się w 2× czasu transformera.

### Etap 3: reset pamięci na końcu bajki

- **hebb_reset 0,919/0,911**, o 0,14 lepiej niż transformer znakowy, także od zera na każdej bajce.
- Wersja impulsowa: +0,11 BPC przy 67% energii (NIE).
- Przycinanie: remis. Reguła delta nie kopiuje imion. Wszystkie warianty wolniejsze niż 2× transformer.

### Etap 4: impulsy także w uwadze, 200M znaków

- imp_all3 (impulsy do ±3) 0,950/0,939 przy 23% energii, wobec transformera 0,929/0,911. Gorszy o 0,02–0,03.
- Przewaga hebb_reset nad transformerem stała (0,13) i nie rośnie z danymi.

### Etap 5: szersza sieć impulsowa

- imp3_w320: 0,845/0,850 przy 55% energii, lepiej od transformera d192 (TAK).
- imp3_w256 przegrywa jednak z transformerem tej samej szerokości (NIE).

### Etap 6: koszt impulsów przy tej samej szerokości

- Impulsy kosztują **0,15 BPC** przy d320 i d448, a koszt nie maleje z szerokością.
- Gęsta hebb_reset d192 (0,789) bije impulsową d448 (0,813) przy tej samej energii.

### Etap 7: nauka na bieżąco bez zapominania (10 zmyślonych słów zamiast rzeczowników)

| Metoda | Spadek bitów nowego słowa (gęsta / impulsowa) | Zmiana BPC |
|---|---|---|
| M1 naiwne douczanie | 34/31% / 16/17% | +0,005 |
| M2 sen (powtórki zaskakujących okien) | 22–35% | +0,006…0,015 |
| **M3 pamięć długa (kNN, bez gradientu)** | **48–51%** | ≈0 |
| M4 statystyki klas (LDA) | niestabilne | do +0,86 |

Kryterium 50% oblane o włos. Retencja i przewaga nad M1 zaliczone. Koszt: 341 MB pamięci.

### Etap 8: pamięć długa poprawiona

- Bramka: gęsta 51,8% (TAK), impulsowa 48,4% (NIE).
- Wersja oszczędna (20 MB, 2,1 µJ): zachowuje 100% zysku (TAK).
- Pamięć + sen: gorzej (NIE).

### Etap 9: fakty o zmyślonych postaciach i pytania o nie

- Wszystkie trwałe metody na poziomie szansy (12,5% ±7).
- Fakty trzyma tylko pamięć w kontekście: d192 30–40%, d320 55–60%.
- Wniosek: wcześniejsze etapy uczyły **formy słowa**, a nie **wiązania imię→cecha**.

### Etap 10: pamięć epizodów (migawki macierzy Hebba) i intensywny sen

- Pierwszy mechanizm trwały powyżej szansy: d320 27%, przy kryterium 30% (NIE); duży rozrzut ziaren (36 i 18%).
- Koszt tekstu ≤ +0,01 (TAK).
- Sen w wagach niszczy tekst (+0,2…0,9 BPC).

### Porównanie z mini-llm-cpu (to repo): zoptymalizowany transformer BPE

| Model | Parametry | BPC | Energia/znak |
|---|---|---|---|
| mini modern d128 L4 | 1,31M | 0,625 | 1,69 µJ |
| mini modern d192 L6 | 3,44M | 0,558 | 4,39 µJ |
| mini modern d384 L8 | 15,7M | **0,494** | 19,4 µJ |
| nasz hebb_reset d192 (znaki) | 1,38M | 0,789 | 6,60 µJ |
| nasz imp_all3 d192 (znaki) | 1,38M | 0,945 | 1,59 µJ |

- Werdykt: **transformer wygrywa na każdej osi**. Przy tej samej jakości zużywa około 30× mniej energii i trenuje się około 10× krócej.
- Główne źródło przewagi to tokenizer BPE, a potem Muon i nowoczesne bloki.

### Etap 11: nasze sieci z BPE, Muonem i sztuczkami mini-llm-cpu

| Wariant | BPC | Energia/znak |
|---|---|---|
| hr_adam (sam BPE) | 0,647 | 2,59 µJ |
| **hr_muon** | **0,602** | 2,59 µJ |
| imp_muon | 0,676 | 1,31 µJ |
| sztuczki C (RMSNorm, bramki itd.) | gorzej o 0,007–0,021 | — |

- Tokenizer daje −0,14 BPC, Muon −0,045 (TAK). Sztuczki architektury pogarszają (NIE).
- Linia transformera: przegrywamy o włos (0,602 wobec 0,595 przy tej samej energii).
- Przepaść 30× zniknęła; jesteśmy praktycznie na linii transformera.

### Etap 12: długi tekst, książki PG-19 (200M znaków)

- **hr_d192 1,639 BPC przy 3,13 µJ**, poniżej granicy transformera (około 1,657). To mała, potwierdzona przewaga (około 0,02 BPC, około 10% mniej energii).
- Przy d320 przewaga znika: transformer d192 T256 ma 1,546 przy 5,73 µJ, a nasza sieć 1,572 przy 7,45 µJ.
- Dłuższy kontekst prawie nie pomaga małym transformerom.

### Etap 13: „strumień wiedzy”, czyli fakty widziane raz i pytania po długim czasie

**Świat testu:**
- 1000 zmyślonych osób × 5 faktów (zwierzę, kolor, jedzenie, zabawka, przyjaciel);
- każdy fakt podany raz, przeplatany bajkami, łącznie około 300 tys. tokenów;
- pytania jednoskokowe („What pet does Bilo have?”) i dwuskokowe („…Bilo's friend…”);
- 2 światy testowe, około 5000 pytań, 95% przedziały Wilsona.

**Rywale:**
- R1: transformer z oknem 1024;
- R2: R1 douczany na bieżąco (siatka 18 ustawień, strojona na osobnym świecie dev);
- R3: idealne wyszukiwanie faktów (RAG).

**Wariant 13b „neurogeneza KV”:** każdy token zapisuje klucz i wartość jako nowy neuron. Ostatnie 24 pozycje pobierają top-1 neuron i łączą go z lokalną uwagą w jednym softmaksie. Bez treningu.

| Metoda | Fakt <256 tok. | 256–1k | 1k–4k | **≥4k** | 2 skoki ≥4k | ΔBPC |
|---|---|---|---|---|---|---|
| nasza Hebb hr192 | 59,8 | 11,5 | 7,7 | **7,6** | 8,3 | 0 |
| nasza Hebb hr320 | 58,8 | 17,9 | 7,3 | **7,6** | 8,1 | 0 |
| transformer okno 1024 (R1) | 99,6 | 85,1 | 7,2 | **7,2** | 8,2 | 0 |
| R2 douczanie (Adam 3e-5, k3) | 66,2 | 43,6 | 7,9 | **8,7** | 9,4 | +0,52 |
| R2 douczanie (Adam 1e-6, k1) | 99,4 | 85,0 | 7,5 | **7,0** | 8,8 | +0,018 |
| **transformer + pamięć KV** | 72,2 | 38,4 | 59,7 | **56,1** [53,9–58,4] | 8,6 | +0,001 |
| transformer + pamięć KV (ostrożna, β−1) | 99,2 | 78,4 | 42,1 | **38,2** | 8,6 | 0 |
| R3 RAG (wyrocznia) | 100 | 99,9 | 98,1 | **97,2** | 8,6 | 0 |

- **S1** (pamięć ≥ R2 + 20 pp, BPC ≤ +0,02): **TAK** (+47 pp).
- **S2** (2 skoki ≥ RAG + 15 pp): **NIE**, wszyscy na poziomie losowym.
- Odkrycie po drodze:
  - po 1 epoce nikt nie wiąże imion z faktami;
  - transformer po 3 epokach przechodzi „skok fazowy” (96–100% przy 8 dystraktorach w kontekście);
  - nasza Hebb zostaje na około 50% przy 2 faktach i 25% przy 4.
- Zastrzeżenia:
  - przewaga należy do **transformera + pamięci**, a nie do sieci Hebba;
  - wynik ma jedno ziarno modelu;
  - rywal z oknem 4096 był nieważny, bo nie nauczył się wiązania imion.

---

## Część D: agent Neuro Chip (symulacja chipa neuromorficznego)

Wyniki podane przez agenta, sprawdzone tylko przez przeczytanie jego raportów.

| Test | Jak | Wynik |
|---|---|---|
| **NC1: uczenie na chipie** | Symulator 6 rdzeni z impulsami i lokalną regułą trzech czynników (impuls × bliskość progu × rozesłany błąd). Cyfry UCI i następny znak Tiny Shakespeare, 3 ziarna. Energia RTX z licznika NVML | Lokalne uczenie **oblało jakość**: cyfry 88,8 wobec 91,1%, tekst 29,8 wobec 35,2% |
| NC1: energia | Chip kontra RTX przy pojedynczym zapytaniu | około **7000× mniej** energii. Ale wobec zwykłego gęstego układu na tym samym chipie tylko **0,77–1,41×**. Przy paczce 4096 RTX odrabia stratę |
| NC1: imp_all3 | Przeliczenie naszej sieci impulsowej | Impulsy wieloimpulsowe dają aż **90% operacji** gęstej sieci. Głowa wyjściowa dominuje koszt |
| **Milion sieci równolegle** | 1M małych sieci (17 tys. wag) na RTX 5090 | **91 mln prognoz/s** (INT8 do 144 mln/s) |
| **NC2: szybki MLP kontra transformer** | Tiny Shakespeare, kontekst 32 znaki, około 408 tys. parametrów, 3 ziarna | MLP 2,292 wobec transformera **2,261** BPC. Trening **2,17× szybszy**, prognoza **4× szybsza**, ta sama trafność top-1 (51,6%). Gałęzie z kanałem wymiany: około +0,03. Próg impulsów: **+0,12–0,13 BPC** |
| NC2: pamięć | Test „my name is alice” | MLP nic nie pamięta poza 32 znakami |
| **NC3: pamięć dla MLP** | Odległy fakt „my name is X” na 128/512/2048/8192 znakach, wybór 1 z 8 imion, 3 ziarna, progi zapisane wcześniej | **MLP + KV 53,5–54%** (losowo 12,5%), ale niestabilnie: 50 / 12,5 / 97,9% między ziarnami. **Hebb 12,5–13%** (losowo). Transformer z pełną uwagą rozsypuje się poza długością treningu (BPC 4,74) |
| NC3: koszt | Krok przy 8192 znakach | KV **2,9× szybciej** niż transformer (43,7 wobec 126,9 µs). W modelu chipa 7,2 wobec 62,3 µJ. Jakość: KV 2,336, transformer 32 ma **2,286** |

---

## Co działa, a co nie (zbiorczo)

| Pomysł | Mała skala | Prawdziwy tekst | Na chipie | Werdykt |
|---|---|---|---|---|
| Impulsy (spike) | ✓ | — | — | Tanie tylko na szacunku energii, kosztują 0,1–0,15 BPC. Oszczędność daje chip, nie impulsy |
| Szybkie wagi Hebba z resetem | ✓ | ✓ | — | Najlepsza nasza sieć, na linii transformera. Nie wiąże faktów |
| Reguła delta | — | — | — | Bez przewagi |
| Przycinanie / wzrost neuronów | ✓ | — | — | Przycinanie lekko pomaga, wzrost nie |
| Samoistny „obszar mowy” | — | — | — | Nie powstaje |
| Sen / douczanie w wagach | ✓ | — | — | Na tekście psuje model albo nic nie daje |
| Lokalna reguła uczenia na chipie | — | — | — | Gorsza od gradientu |
| Pamięć epizodyczna / „neurogeneza KV” | ✓ | ✓ | ✓ | Działa (około 55%, bez treningu), ale to znana technika, a RAG jest lepszy |
| Łączenie dwóch faktów | — | — | — | Nikt nie potrafi, więc tu jest szansa |

## Proponowany następny krok

Pamięć, która **szuka dwa razy**. Najpierw znajduje „przyjaciel Bilo to Teva”, potem z „Tevy” robi nowe zapytanie i znajduje jej fakt. Próg sukcesu, zapisany przed testem: 2 skoki ≥4k ≥ RAG + 15 pp przy ΔBPC ≤ 0,02. Jeśli wyjdzie, to pierwsza rzecz, w której wygrywamy z transformerem i z RAG. Uczenie ze wzmocnieniem (RL) zostało odłożone na później.

## Pliki

- `siec-zlozona/PLAN.md`: pełny dziennik etapów 1–13 z rejestracjami przed wynikami.
- `siec-zlozona/*.py`: kod.
  - Etapy: `zlozona.py`, `etap2.py`–`etap11.py`, `dlugi.py`.
  - Strumień wiedzy: `strumien.py` (dane, trening, ocena).
  - Pamięć KV: `pamiec.py`.
  - Podsumowanie z przedziałami ufności: `analiza13.py`.
- `siec-zlozona/wyniki13/`: wyniki etapu 13 w JSON.
- `moduly-mowy/PLAN.md`: mała skala (obszar mowy, testy 1–6).
- `neuro-chip/`: raporty agenta Neuro Chip (NC1, równoległe, NC2, NC3).
- `research/`: przegląd literatury i kierunków oraz konsultacja z Opus 5.6.
