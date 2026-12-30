# Czy impulsy oszczędzają energię?

**Lokalne uczenie nie spełniło kryterium jakości w żadnym zadaniu.** Najbardziej obiecujący wariant dla pojedynczych zapytań to podział pracy. Po treningu na GPU symulator zachował trafność, a przy pojedynczych zapytaniach przewidywał niski koszt. Przewaga na fizycznym chipie pozostaje do sprawdzenia.

**Decyzja dla projektu.** Nie zastępowałbym teraz treningu gradientowego tą regułą. Do próby na sprzęcie wybrałbym wnioskowanie po treningu na GPU. Dla imp_all3 trzeba zmierzyć również koszt wejść wieloimpulsowych i słownika. Sam odsetek aktywnych neuronów ukrytych mocno zawyża oczekiwane oszczędności.

## 01 · Co zmierzono

Na RTX 5090 wykonałem trening i odczytałem zużycie energii całej karty z licznika NVIDIA. Na Macu uruchomiłem symulator, który przekazuje impulsy, zmienia wagi i liczy koszt przewidywany dla hipotetycznego chipa. **Trafność obu metod pochodzi z wykonywania sieci. Tylko energia i czas RTX są pomiarami sprzętu.** Czas wykonywania Pythona na Macu nie służy do porównania.

| Test po treningu | Uczenie lokalne | Gradient na RTX | Strata lokalnej metody | Limit straty |
|---|---:|---:|---:|---:|
| Cyfry, trafność | 88,78% | 91,10% | 2,32 pkt proc. | 2,00 |
| Następny znak, trafność | 29,75% | 35,19% | 5,44 pkt proc. | 2,00 |
| Tekst, bity na znak ↓ | 3,626 | 3,311 | 0,315 | 0,100 |

Wyniki są średnimi z trzech inicjalizacji. Bity na znak mierzą, jak mocno model wierzył w prawidłowy znak. Mniej znaczy lepiej. Cyfry są blisko granicy, a trzy próby nie rozstrzygają istotności statystycznej.

| Ziarno | Cyfry lokalnie / RTX | Tekst lokalnie / RTX | Bity na znak lokalnie / RTX |
|---|---:|---:|---:|
| 0 | 88,59% / 91,76% | 29,30% / 34,84% | 3,636 / 3,349 |
| 1 | 88,93% / 91,32% | 30,22% / 35,20% | 3,624 / 3,286 |
| 2 | 88,81% / 90,21% | 29,74% / 35,54% | 3,617 / 3,297 |

## 02 · Energia i czas przy pracy pojedynczo

Jedna predykcja albo jeden krok uczenia łącznie z predykcją i aktualizacją obu warstw. Kolumny podają **µJ na przykład** i **µs na przykład**. Czas wynika z ciągłej serii, bez oczekiwania na następne dane.

| Zadanie i faza | Chip µJ | Chip µs | RTX µJ | RTX µs | Gęsty układ µJ | Gęsty układ µs |
|---|---:|---:|---:|---:|---:|---:|
| Cyfry, predykcja | 0,166 | 1,328 | 1 164 | 10,236 | 0,128 | 0,333 |
| Cyfry, uczenie | 0,441 | 2,806 | 2 000 | 18,426 | 0,399 | 1,023 |
| Tekst, predykcja | 0,163 | 1,435 | 1 222 | 10,236 | 0,230 | 0,591 |
| Tekst, uczenie | 0,541 | 4,157 | 2 210 | 18,440 | 0,729 | 1,844 |

Chip i gęsty układ są modelami z mocą bazową po 100 mW i pamięcią na miejscu. Gęsty układ wykonuje macierze tej samej sieci ze wszystkimi zerami. Koszt odpowiada metodzie gradientowej. To kontrola wpływu wielkości sprzętu, niezależna od pomiaru RTX.

<!--BARS-->

**Skąd wielki odstęp od karty?** Przy jednym przykładzie mała sieć zajmuje tylko ułamek zasobów RTX. Płacimy za pracującą kartę, uruchamianie operacji i obsługę danych. Przy jednakowej mocy bazowej przewaga chipa spada na tekście do 1,41× przy predykcji i 1,35× przy nauce. Na cyfrach chip zużywa odpowiednio o 29% i 11% więcej energii niż gęsty układ. Ten ostatni ma krótszy czas we wszystkich czterech scenariuszach.

## 03 · Werdykt według zamrożonego planu

Przed pierwszym treningiem zapisałem PLAN.md i jego sumę SHA-256. Wskaźniki poniżej to ilorazy średnich. Wartość powyżej 1 oznacza korzyść chipa. Każdy warunek I, U i T wymaga również Q.

| Kryterium | Próg | Cyfry | Tekst | Decyzja dla obu |
|---|---|---:|---:|---|
| Q, jakość | ≥85% cyfr, ≥25% tekstu i limity z tabeli 01 | −2,32 pkt | −5,44 pkt | Niezaliczone |
| I, energia predykcji | ≥10× i Q | 7 029× | 7 480× | Brak Q |
| U, energia nauki | ≥5× i Q | 4 537× | 4 086× | Brak Q |
| T, czas predykcji / nauki | ≥2× w każdej fazie i Q | 7,71× / 6,57× | 7,13× / 4,44× | Brak Q |
| R, płyta 1,8 W względem RTX, predykcja / nauka | ≥10× / ≥5× | 480× / 384× | 470× / 290× | Sam koszt spełnia próg |
| R, gęsty układ względem chipa, predykcja / nauka | ≥2× / ≥2× | 0,77× / 0,90× | 1,41× / 1,35× | Niezaliczone |

**R odpada dwukrotnie.** Nie ma równorzędnej jakości ani dwukrotnej przewagi nad małym gęstym układem. Nawet przy wyrównaniu jakości, aby osiągnąć dwukrotną oszczędność w obu fazach, moc bazowa chipa musiałaby spaść do ok. 14 mW dla cyfr lub 58 mW dla tekstu przy niezmienionych pozostałych kosztach i gęstym układzie 100 mW. Jest to rachunek warunkowy.

## 04 · Kiedy zmienia się wynik

**Kontrola z identycznymi wagami, dodana po testach głównych.** Powtórzyłem trening GPU, wgrałem wagi do symulatora i przeliczyłem cały test. We wszystkich sześciu parach trafność zgadzała się z pierwotną do 0,000001 w skali 0–1, a wynik bitowy do 0,00001. Spadek jakości w tej próbie wiąże się z regułą uczenia. Symulacja w FP32 nie sprawdza skutków zaokrąglania na chipie.

| Predykcja z wagami GPU | Cyfry µJ | Tekst µJ | Cyfry µs | Tekst µs |
|---|---:|---:|---:|---:|
| Chip, 0,1 W, model | 0,167 | 0,151 | 1,339 | 1,325 |
| Płyta, 1,8 W, model | 2,443 | 2,403 | 1,339 | 1,325 |
| RTX, pojedynczo | 1 164 | 1 222 | 10,236 | 10,236 |
| RTX, paczka 64 | 37,24 | 38,09 | 0,288 | 0,288 |
| RTX, paczka 4096 | 1,591 | 2,233 | 0,0055 | 0,0060 |

**Duża paczka odwraca wynik względem płytki.** Przewaga karty na tekście jest niewielka i mieści się w niepewności modelu. Czas w tabeli dla paczek to czas paczki podzielony przez jej wielkość. Jedno zapytanie czeka na całą paczkę. Przykładowo 4096 znaków zajmuje karcie około 24,6 µs. W generowaniu tekstu kolejne znaki jednego ciągu zależą od poprzednich. Tak duża paczka wymaga wielu niezależnych kontekstów.

Przy **uczeniu z paczką 64** RTX zużył 75,51 µJ na cyfrę i 78,55 µJ na znak, po ok. 0,576 µs na przykład. To pomiar przepustowości ze zmianą wag raz na paczkę. Nie oceniałem jakości tego wariantu. W kontroli 4096 powtarzam cyklicznie dane, bo test cyfr ma 1797 przykładów. Pierwszą próbę tej kontroli przerwał błędny indeks przy zbyt krótkim zbiorze. Po poprawce powtórzyłem wszystkie sześć prób kontroli. Testy główne używają mniejszych paczek.

## 05 · Co naprawdę dzieje się w symulatorze

**Dane.** [UCI Optdigits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) ma 3823 obrazy treningowe i 1797 testowych od innych autorów. Próg 8 z 16 zamienia 64 pola na bity. Sześć przejść daje 22 938 aktualizacji na ziarno. W [Tiny Shakespeare](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt) zostawiłem małe litery angielskie i pojedyncze odstępy. Model przewiduje znak z czterech poprzednich. Pierwsze 24 004 i ostatnie 5004 znaki dają rozłączne fragmenty, 48 000 kroków po dwóch przejściach i 5000 ocen. To małe zadanie językowe, dalekie od pełnego modelowania książek.

**Sieć.** Sześć rdzeni w układzie 2 × 3. Rdzeń wejściowy wysyła aktywne adresy do czterech rdzeni po 32 neurony progowe. Ich impulsy trafiają do rdzenia wyniku z 10 lub 27 klasami. Każde wejście i warstwa ukryta mają dodatkową stałą jedynkę dla przesunięcia. Stan zeruje się między przykładami. Rdzeń przechowuje swoje wagi oraz lokalną projekcję błędu. Ze stałą rezerwą 4096 B na stan i kolejki największy rdzeń zajmuje 13 696 B albo 21 504 B przy limicie 192 KiB. To rezerwa projektowa bez symulacji przepełnienia buforów.

**Uczenie.** Wyjście oblicza prawdopodobieństwa przez softmax i rozsyła różnicę między etykietą a prognozą. Każda waga ukryta zmienia się proporcjonalnie do iloczynu trzech czynników. Pierwszy to impuls na wejściu, drugi to bliskość progu neuronu (wartość bezwzględna potencjału poniżej 0,5), trzeci to błąd przeliczony przez stałą lokalną macierz losową. Wyjście uczy się z aktywnych impulsów i błędu swojej klasy. To nadzorowana reguła z rozsyłaniem błędu. Nie wymaga przesyłania aktualnych wag wstecz. Na GPU użyłem zamiast losowej macierzy rzeczywistej transpozycji wag wyjścia i tego samego przybliżenia pochodnej progu. Krok SGD sprawdziłem względem automatycznego różniczkowania PyTorch.

| Średnio na przykład | Synapsy obsłużone | Wagi zmieniane¹ | Pakiety | Przejścia łączy | Udział mocy bazowej |
|---|---:|---:|---:|---:|---:|
| Cyfry, predykcja | 3 082 | 0 | 116 | 175 | 80% |
| Cyfry, uczenie | 3 094 | 1 019 | 156 | 234 | 64% |
| Tekst, predykcja | 1 324 | 0 | 44 | 66 | 88% |
| Tekst, uczenie | 1 275 | 792 | 151 | 225 | 77% |

¹ Liczba wykonanych aktualizacji, także gdy zmiana jest zbyt mała, by zmienić zapis FP32. Przy predykcji aktywne jest średnio 23,26% neuronów ukrytych na cyfrach i 19,02% na tekście.

## 06 · Punkty odniesienia z rzeczywistych układów

Zdarzenie synaptyczne to dostarczenie jednego impulsu do jednego połączenia. Jeden impuls może dotrzeć do wielu synaps przez kilka łączy. Kreska oznacza brak porównywalnego parametru w przywołanych źródłach. Moc podczas pracy i moc bezczynności są rozdzielone.

| Układ i źródła | Energia zdarzenia | Impuls i przesył | Lokalna pamięć lub połączenia | Moc | Nauka na chipie |
|---|---|---|---|---|---|
| Intel Loihi 2, [pomiary Intel Labs](https://flagship.kip.uni-heidelberg.de/jss/HBPm?m=displayPresentation&mEID=8950&mI=235#page=16), [opis](https://www.intel.com/content/dam/www/central-libraries/us/en/documents/neuromorphic-computing-loihi-2-brief.pdf#page=7), [tab. 4](https://arxiv.org/pdf/2605.00146#page=30) | 7,8 pJ, 0,66 ns | 56 pJ i 4,4 ns na aktualizację neuronu, osobny impuls i łącze bez wyceny | 192 KB/rdzeń współdzielone | 1,70–1,83 W baza płytki Oheo Gulch | Programowalny trzeci czynnik |
| Intel Loihi 1, [Davies i in., tab. 2](https://think.in2p3.fr/wp-content/uploads/2021/11/Intel-LOIHI.pdf#page=15), [Intel](https://www.intel.com/content/dam/www/central-libraries/us/en/documents/neuromorphic-computing-loihi-2-brief.pdf#page=7) | min. 23,6 pJ, prognoza przed produkcją | 1,7 pJ lokalnie, poziomo 3 pJ i 4,1 ns, pionowo 4 pJ i 6,5 ns | 208 KB/rdzeń łącznie | — | Aktualizacja STDP zależna od czasu impulsów 120 pJ w tym modelu |
| IBM TrueNorth, [Merolla i in.](https://nimam4.github.io/IBM_TrueNorth.pdf#page=5), [opis routingu](https://apt.cs.manchester.ac.uk/ftp/pub/apt/theses/Stromatias16_phd.pdf#page=68) | 26 pJ z całości poboru przy 20 Hz i 128 synapsach | 2,3 pJ/przejście według opracowania | 256 × 256 połączeń/rdzeń | 72 mW w tym teście, baza — | Trening poza chipem |
| IBM NorthPole, [IBM Research](https://research.ibm.com/publications/neural-inference-at-the-frontier-of-energy-space-and-time), [projekt](https://indico.cern.ch/event/1330797/contributions/5776096/attachments/2816945/4918014/Akopyan_ACAT_2024_v2.pdf#page=14) | Gęste obliczenia, brak odpowiednika | — | 192 MB na 256 rdzeni, średnio 0,75 MB, dodatkowo 32 MB wejścia i wyjścia | — | Układ do wnioskowania |
| SpiNNaker2, [pełny chip](https://arxiv.org/abs/2607.24396), [prototyp](https://arxiv.org/pdf/2103.08392#page=9), [e-prop](https://pmc.ncbi.nlm.nih.gov/articles/PMC9742366/) | Prototyp NEF ok. 10 pJ na równoważne zdarzenie lub ok. 20 pJ według operacji sprzętu dla większych wymiarów, tylko dynamika | Sieć rozsyłająca, koszt — | 128 KB/rdzeń łącznie z kodem | Baza pełnego chipa poniżej 250 mW | Programowo, m.in. e-prop na prototypie |
| BrainScaleS-2, [Heidelberg](https://indico.cern.ch/event/998085/attachments/2225065/3768605/BrainScaleS%20-%20custom%20ASICs%20for%20accelerated%20analog%20neuromorphic%20computing_public.pdf#page=24), [pamięć](https://www.kip.uni-heidelberg.de/Veroeffentlichungen/download.php/6887/temp/4593.pdf#page=25), [pomiar](https://www.nature.com/articles/s42256-021-00388-x) | Rząd 10 pJ według prezentacji | — | 256 × 128 wag 6-bitowych na ćwiartkę | 175 mW w pracy, bez hosta i FPGA, baza — | Dwa procesory plastyczności |

Liczby pochodzą z różnych zadań, technologii i granic pomiaru. Nie dają rankingu chipów. Zwłaszcza 26 pJ TrueNorth uwzględnia już moc całkowitą. Nie doliczam jej ponownie.

## 07 · Założenia i kontrola rachunku

**Wszystkie stałe bez bezpośredniego pomiaru są założeniami.** Symulator łączy parametry z różnych generacji układów. To model porównawczy bez dokładnego odwzorowania instrukcji, precyzji i harmonogramu Loihi 2.

* **Synapsy i neurony.** Z tabeli Intela przyjmuję 7,8 pJ za synapsę, z czego umownie 5 pJ to odczyt. W 56 pJ na neuron mieszczą się umowne dwa odczyty i dwa zapisy. Dla zmiany wagi zakładam 120 pJ z jednym odczytem i zapisem łącznie, przez analogię do innej reguły z Loihi 1. Podział tych cen na składniki jest szacunkowy. Realizacja FP32 za tę cenę na fizycznym chipie jest optymistyczna.
* **Pamięć i liczenie.** [Zestawienie Horowitza dla 45 nm](https://twins.ee.nctu.edu.tw/courses/ca_23/class%20note/CA_lec01-chapter%201-Fundamentals.pdf#page=42) daje 0,9 pJ za dodanie i 3,7 pJ za mnożenie FP32. Przyjmuję 4,6 pJ za parę MAC, 5 pJ za odczyt lub zapis słowa 32-bitowego według małej SRAM 8 KB. Zapis, stosowanie tej ceny do większych pamięci i 0,9 pJ za pomocniczą operację skalarną są przybliżeniami. W małych modelach zakładam dane na układzie. Pełny pomiar RTX obejmuje rzeczywisty ruch pamięci.
* **Czas i komunikacja.** Kolejka obsługuje każdy pakiet według czasu przyjścia, poziomo przed pionem. Kopia dla każdego docelowego rdzenia. Ceny i czasy przejść oraz 1,7 pJ na utworzenie pakietu przenoszę z Loihi 1. Zakładam przyjęcie jednego pakietu na ns na źródło i kierunek łącza, bez dodatkowego kosztu dłuższego pakietu z błędem. Rdzeń obsługuje synapsy szeregowo po 0,66 ns, neurony po 4,4 ns, zmianę wagi po 4 ns. Przyjmuję 1 ns na pomocniczą operację, osiem takich operacji na klasę dla softmax, 190 ns synchronizacji na fazę na wzór minimalnego kroku Intela. Dwie fazy w predykcji i trzy w nauce. Czas zależy od najpóźniejszego rdzenia i kolejek. Aktualizacja wyjścia nakłada się na odesłanie błędu i uczenie warstwy ukrytej.
* **Moc.** Energia w pJ to suma obliczeń, odczytów, zapisów, komunikacji i iloczynu mocy w mW oraz czasu w ns. 100 mW to założenie bazowe. Wariant płytki zastępuje je przez 1800 mW, bez dodatkowego opóźnienia. Poza granicą są host, wczytanie wag, kodowanie danych, ruch zewnętrzny i przerwy między przykładami.
* **Gęsty układ.** Zakładam 64 MAC/ns, 128 B/ns, 16 operacji skalarnych/ns i 16 pakietów/ns. Czas macierzy jest większą z wartości dla przepustowości obliczeń i pamięci, do tego doliczam operacje skalarne i komunikację. Jedno przejście po 5,2 pJ na aktywację lub błąd. Ponowne użycie wag w paczce, scalona aktualizacja SGD, bez zapisu pełnej macierzy gradientu i bez gradientu wejścia. Dokładne wzory zawiera funkcja `dense` w `chip.py`.
* **RTX.** [Licznik NVML](https://docs.nvidia.com/deploy/nvml-api/620/api/group__nvmlDeviceQueries.html) podaje mJ. Dzielę różnicę odczytów przez liczbę przykładów. Zsynchronizowany czas obejmuje wywołania CUDA Graph, wybieranie danych w pamięci GPU i obliczenia. Rozgrzewka poza pomiarem. FP32, bez TF32. Na granicach pomiarów brak innych procesów obliczeniowych GPU. Okna główne 0,42–0,89 s są krótkie, a licznik dotyczy całej karty. Np. energia predykcji tekstu wahała się od 1161 do 1343 µJ. Bez oddzielnego miernika nie znam błędu telemetrii.
* **Sprawdzenie modelu GPU.** Te same ceny obliczeń i pamięci z czasem RTX i średnią mocą bez pracy przez sekundę przed i po serii (74,7 W dla cyfr, 86,7 W dla tekstu) dają w przybliżeniu 765 i 888 µJ na predykcję oraz 1377 i 1600 µJ na naukę. To zaniżenie względem licznika o ok. 27–34%. Prosty model pomija m.in. część kosztów uruchamiania operacji i hierarchię pamięci. W werdykcie korzystam z pomiaru brutto. Moc po rozgrzewce obejmuje stan zegarów i układów karty.

## 08 · Co to oznacza dla imp_all3

**3,61% aktywnych neuronów MLP nie oznacza 3,61% kosztu sieci.** Przeliczyłem dwa zapisane przebiegi `imp_muon_m0_s0` i `s1` z etapu 11. To oddzielny rachunek na token BPE, bez nowego treningu tej architektury. Wcześniejszy wynik ok. 0,677 bitu/znak dotyczy innego tekstu i słownika.

* Przy szerokości 192 kod wejściowy produkuje średnio 264, 282 i 245 impulsów jednostkowych w trzech miejscach bloku. Kod −3 do 3 może uruchomić jedno połączenie wielokrotnie. W trzech blokach wychodzi 1,200 mln dodawań wobec 1,327 mln gęstych MAC w tych samych projekcjach. To aż **90,4% liczby operacji**. Na sprzęcie z impulsem przenoszącym wartość rachunek może się zmienić. Potrzebny jest licznik niezerowych adresów oraz koszt takiej operacji.
* Przy założonych 7,8 pJ za zdarzenie i 9,6 pJ za MAC z odczytem lokalnym projekcje kosztują 9,36 wobec 12,74 µJ/token. Gęste wyjście 192 × 4096 to 786 432 wagi, czyli 3 MiB w FP32. Jednokrotny odczyt z lokalnej pamięci i MAC kosztują 7,55 µJ/token. Skrajny wariant czytania każdej wagi z DRAM po 640 pJ według tego samego zestawienia 45 nm daje 507 µJ/token. To ilustracja kosztu przenoszenia wag, bez utożsamiania go z pamięcią RTX.
* Udział wyjścia wynosi 70,7% w starym rachunku i 42,4% w uproszczonym wariancie lokalnym z odczytami. Ten drugi liczy pozostałe 91 584 MAC po 9,6 pJ i pomija ruch między rdzeniami, stan Hebba poza licznikiem MAC, synchronizację oraz moc bazową. Nie jest pełną prognozą dla sieci.

**Najbardziej informacyjny następny pomiar** to uruchomienie jednego bloku i pełnego wyjścia z tymi samymi wagami, ograniczoną precyzją i licznikami ruchu na fizycznym układzie. Dopiero czas, pobór płytki oraz bity na znak po kwantyzacji pozwolą ocenić przydatność dla imp_all3.

## 09 · Pliki i powtarzalność

W katalogu `neuro` archiwum są `PLAN.md`, `PLAN.sha256`, kod symulatora `chip.py`, zbiór testów `test_chip.py`, wspólna inicjalizacja `common.py`, pomiar `gpu.py`, kontrola `control.py`, analiza `analyze.py` i przeliczenie `stage11.py`. Dane liczbowe są w `results/summary.json`, `results/comparison.csv`, `results/components.csv` i `results/stage11.json`. Pliki dla poszczególnych prób zawierają liczniki i odczyty energii. Instrukcja jest w `README.md`. Publiczne dane wejściowe pobiera `fetch.sh`.
