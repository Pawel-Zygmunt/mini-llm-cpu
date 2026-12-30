# Samoorganizująca się sieć, która uczy się szybciej niż LLM: przegląd i kierunki

29 grudnia 2026 · przygotowane na podstawie folderu `Badania-SNN` (eksperymenty 01–B68) i literatury z lat 2017–2026

## Teza w jednym zdaniu

Człowiek uczy się szybko nie dlatego, że jego sieć rośnie, ale dlatego, że **reguła uczenia i reguła budowy mózgu zostały wyuczone przez ewolucję na milionach pokoleń zadań**. Przełom najpewniej nie leży w kolejnym ręcznie zaprojektowanym mechanizmie wzrostu, tylko w tym, żeby **wyuczyć regułę plastyczności i wzrostu**, a potem sprawdzić, czy sieć startująca prawie od zera uczy się nią nowych zadań szybciej niż Adam i LLM.

## Dlaczego badania kręcą się w kółko

Wzorzec powtarza się w raportach od B47 do B68:

1. Człowiek projektuje mechanizm (ciekawość, wzrost, podsieci, pamięć, sterownik pytań).
2. Mechanizm działa na zadaniu, do którego go zaprojektowano.
3. Prosty punkt odniesienia osiąga to samo: licznik trójek w B51, gotowe cechy w B52, przesuwanie wierszy w B53, warunek bez impulsu w B55 i B56, reguła pory dnia w B57, program Sonneta w B60.
4. Raport słusznie pisze „zaprogramowane przez człowieka” i pojawia się kolejny mechanizm.

| Obserwacja z folderu | Co z niej wynika |
|---|---|
| Rosnąca sieć 02: 67,9%, prosty odczyt: 93,9% | Wzrost nie był wąskim gardłem |
| B65: GRU stała 87,95%, rosnąca 87,64%, wzrost z przebudową 87,52% | Brak przewagi wzrostu przy tym samym budżecie |
| B66: swobodna GRU 0/64, GRU z pamięcią i kopiowaniem 64/64 | Zadziałała szybka pamięć epizodyczna, nie struktura |
| B67/B68: impulsy i wzrost znikły z modeli rozmownych | Cel badań przesunął się z plastyczności na rozmowę |
| B68 „kolejność”: 100% tylko wtedy, gdy wystarczy jedno zdanie, 119/256 w środku łańcucha | Testy mierzą często skrót, nie rozumowanie |

Każdy eksperyment odpowiada więc na pytanie „czy ten mechanizm, który wymyśliłem, coś daje”. Pytanie, które daje przełom, brzmi inaczej: „**jaka reguła lokalnych zmian, znaleziona automatycznie, daje najszybszą naukę na zadaniach, których nie widziała**”.

## Co mówi literatura

### 1. Plastyczność i wzrost struktury

- **Utrata plastyczności jest realnym problemem.** Zwykłe sieci uczone ciągle tracą zdolność nauki, aż uczą się nie lepiej niż płytka sieć. Pomaga ciągłe dodawanie różnorodności, np. ponowne losowanie rzadko używanych neuronów (*continual backpropagation*). To najmocniejszy argument za „neurogenezą”: odnowa jednostek, a nie samo powiększanie sieci. [Dohare i in., Nature 2024](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11338828/)
- **Dynamiczne rzadkie sieci** (RigL i pokrewne) przycinają słabe połączenia i dorastają nowe tam, gdzie gradient jest duży. Dają podobną dokładność przy mniejszej liczbie połączeń. [Przegląd DST](https://arxiv.org/html/2306.12230v2) · [Wiki rosnących sieci, m.in. GradMax](https://growingnet.github.io/growing_wiki/overview/index.html)
- **Samoorganizujące się sieci w uczeniu ciągłym** osiągają raczej remis z mniejszą liczbą parametrów niż wyraźną wygraną nad stałą architekturą. Przykład: FlowGenesis na Split CIFAR-100. [FlowGenesis](https://arxiv.org/html/2610.35108) · [Rosnące SOM z powtórkami](https://arxiv.org/html/2608.27662v1) · [SatSOM](https://arxiv.org/html/2506.10680v5)
- **Wniosek:** nie znalazłem pracy, w której sam wzrost struktury daje wyraźnie szybszą naukę nowych zadań niż dobrze dobrana stała sieć. Twoje wyniki z B65 to potwierdzają.

### 2. Reguła uczenia jako coś, czego się uczy (najważniejsze)

- **Neural Developmental Programs.** Mała sieć, wspólna dla wszystkich komórek, steruje wzrostem sieci w trakcie „życia” agenta, korzystając tylko z lokalnej komunikacji. Rozszerzenia dodają hamowanie boczne dla różnorodności neuronów i naukę po zakończeniu wzrostu, od pustej albo losowej sieci. [Najarro, Sudhakaran, Risi 2023](https://arxiv.org/abs/2307.08197v1) · [Kod NDP](https://github.com/enajx/NDP) · [Samoskładające się sieci 2024](https://arxiv.org/html/2406.09787v1) · [Rosnące sieci do sterowania](https://arxiv.org/html/2405.08510v1)
- **VSML.** Każda synapsa to ta sama mała sieć rekurencyjna. Meta-uczenie znalazło algorytmy uczenia działające przez szybkie skojarzenia, bez gradientu w czasie testu, które uogólniały się poza dane treningowe. To bodaj najbliższa Twojemu celowi linia badań. [Kirsch, Schmidhuber, NeurIPS 2021](https://ar5iv.labs.arxiv.org/html/2012.14905) · [Kod](https://github.com/louiskirsch/vsml-neurips2021)
- **Różniczkowalna plastyczność i Backpropamine.** Gradient optymalizuje jednocześnie wagi i to, jak bardzo każde połączenie jest plastyczne, a sieć sama wytwarza sygnał neuromodulacji. Zyski były realne, ale skromne. [Miconi i in. 2018](https://arxiv.org/abs/1804.02464) · [Backpropamine, ICLR 2019](https://arxiv.org/abs/2002.10585v1) · [Wersja impulsowa](https://arxiv.org/pdf/2106.02681)
- **Ewolucja reguł plastyczności.** Reguły odkryte ewolucją umożliwiają naukę z kilku przykładów. Bardzo różne wzory dają podobne zachowanie, a drobne zmiany architektury zmieniają postać reguły. Wąskie gardła i regularyzacja pomagają uzyskać czytelne reguły. Meta-uczenie działa już w dużych sieciach impulsowych z pobudzeniem i hamowaniem. [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/file/dc1c478d31a5ed977309b6bec2d8c339-Paper-Conference.pdf) · [Confavreux i in., PLOS CB 2025](https://www.biorxiv.org/content/10.1101/2024.06.17.599260.full.pdf) · [Agent zbieracz](https://arxiv.org/html/2403.13649v1) · [Reguły dla głębokich sieci](https://pmc.ncbi.nlm.nih.gov/articles/PMC10066328)
- **Meta-uczenie kompozycyjności.** Zwykła sieć meta-uczona na strumieniu zadań kompozycyjnych osiągnęła ludzki poziom uogólniania systematycznego w pseudojęzyku. Ograniczenie: działa, gdy nowe zadanie przypomina zadania z meta-treningu. [Lake, Baroni, Nature 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10620072) · [Krytyka 2026](https://arxiv.org/pdf/2611.37618)
- **Ostrzeżenie: wyuczone optymalizatory.** VeLO kosztował ponad 4000 miesięcy TPU, a niezależna ocena nie potwierdziła ani ogólności, ani szybkości wobec Adama. Meta-uczenie łatwo przeucza się do rozkładu zadań. [VeLO](https://arxiv.org/pdf/2211.09760) · [Rezk i in. 2023](https://proceedings.mlr.press/v239/rezk23a.html)

### 3. Dlaczego człowiek uczy się z mniejszej ilości danych

- **Różnica danych jest ogromna.** Dziecko do ok. 10 lat słyszy rzędu 10–100 mln słów, Llama 3.1 widziała ok. 15 bln tokenów, czyli 3–5 rzędów wielkości więcej. [Frank 2023](https://sites.socsci.uci.edu/~lpearl/colareadinggroup/readings/Frank2023_ChildrenLLMs.pdf)
- **Ale mózg nie startuje od zera.** Zador: zwierzęta polegają na wrodzonych regułach budowy połączeń, skompresowanych w genomie. Taka „genomowa wąska szyjka” daje wrodzone zdolności i działa jak regularyzacja. W eksperymencie sieci dało się skompresować o kilka rzędów wielkości przy zachowaniu dużej części wyniku. [Zador 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6704116) · [Shuvaev i in., PNAS 2024](https://repository.cshl.edu/41661/1/10.1073.pnas.2409160121.pdf)
- **Systemy uczenia uzupełniające się.** Hipokamp zapamiętuje pojedyncze zdarzenia od razu, kora powoli buduje wiedzę ogólną, a powtórki we śnie przenoszą jedno do drugiego. Twoje B66–B67 odkryły to empirycznie: zadziałała szybka pamięć z kopiowaniem. [Kumaran, Hassabis, McClelland 2016](https://web.stanford.edu/~jlmcc/papers/KumaranHassabisMcClelland16FinalMS.pdf) · [Przegląd powtórek, Hayes i in.](https://arxiv.org/pdf/2104.04132v2.pdf) · [Generative replay](https://arxiv.org/pdf/1705.08690)
- **BabyLM** (do 100 mln słów): wygrały model dyfuzyjny, mieszanka ekspertów i nauka przez interakcję z nauczycielem. Moc obliczeniowa i wynik nie są ściśle powiązane. [Wyniki 2025](https://aclanthology.org/2025.babylm-main.28)

### 4. Gdzie małe sieci już wygrywają z dużymi LLM

- **ARC Prize 2025.** Model TRM z 7 mln parametrów osiągnął 45% na ARC-AGI-1 i 8% na ARC-AGI-2, więcej niż wiele dużych LLM. Niezależna analiza pokazała, że dużą część wyniku dają rozszerzanie danych w teście i głosowanie. Zwycięzcy Kaggle używali dostrajania na każdym zadaniu w trakcie testu. CompressARC osiągnął ok. 4% bez żadnego wstępnego treningu. Motyw roku: pętla poprawiania rozwiązania dla każdego zadania. [Raport ARC 2025](https://arxiv.org/html/2601.10904) · [Analiza wyników](https://arcprize.org/blog/arc-prize-2025-results-analysis) · [TRM](https://arxiv.org/abs/2510.04871) · [Analiza TRM](https://arxiv.org/html/2512.11847v1)
- **Atari 100k** (ok. 2 godziny gry): EfficientZero i BBF przekraczają poziom człowieka. Szybka nauka bierze się z modelu świata, planowania i powtórek. [EfficientZero](https://arxiv.org/abs/2111.00210) · [BBF](https://ar5iv.org/html/2305.19452)
- **Uczenie w trakcie działania.** Titans i Hope dodają pamięć, która uczy się podczas odpowiadania, z kilkoma poziomami szybkości zmian. To szybka plastyczność wewnątrz zwykłego modelu. Wyniki pochodzą od autorów. [Titans](https://arxiv.org/html/2501.00663v1) · [Nested Learning / Hope](https://arxiv.org/pdf/2512.24695v1)
- **Monty (Thousand Brains Project).** Uczenie czuciowo-ruchowe ze skojarzeniami w stylu Hebba, szybkie i ciągłe, na rozpoznawaniu przedmiotów 3D. Projekt jest na wczesnym etapie. [Monty 2025](https://arxiv.org/abs/2507.04494v1)

### 5. Impulsy i reguły „biologiczne”: uczciwy bilans

- **Energia:** przewaga sieci impulsowych jest realna tylko w wąskich warunkach, głównie na sprzęcie neuromorficznym. Na GPU zwykle jej nie ma. Liczby z prac często pochodzą z modeli kosztu, nie z pomiarów. [Yan i in.](https://arxiv.org/html/2409.08290v3) · [SpikeGPT](https://arxiv.org/html/2302.13939v5) · [Prawa skalowania impulsowych modeli języka](https://arxiv.org/pdf/2610.15146)
- **Reguły lokalne zamiast propagacji wstecznej:** część zbliża się do niej na ImageNet (sign-symmetry), inne przegrywają na trudnych zadaniach (feedback alignment, część target propagation). [Xiao i in. 2018](https://arxiv.org/pdf/1811.03567)
- **Wniosek:** impulsy to sposób wykonania, nie źródło szybkiej nauki. Warto do nich wrócić, gdy znajdziesz regułę, która działa, i zechcesz ją uruchomić oszczędnie.

## Bilans

| Kierunek | Szybka nauka nowych zadań | Brak zapominania | Mało mocy obliczeniowej | Siła dowodów |
|---|---|---|---|---|
| Ręcznie projektowany wzrost | — | ✓ | — | Słaba, Twoje wyniki ją podważają |
| Impulsy (SNN) | — | — | ✓ | Tylko energia na specjalnym sprzęcie |
| Wyuczona reguła plastyczności i wzrostu | ✓ | ✓ | ✓ | Obiecująca, mała skala |
| Szybka pamięć + powolna konsolidacja | ✓ | ✓ | ✓ | Mocna w teorii, dobra w praktyce |
| Mała sieć + dostrajanie na każdym zadaniu | ✓ | — | ✓ | Mocna na ARC |
| Duży LLM | ✓ | — | — | Mocna, ale ogromny koszt |

## Proponowane kierunki

### Kierunek A, główny zakład: wyuczyć regułę, nie sieć

```mermaid
flowchart LR
  E[Pętla zewnętrzna<br/>ewolucja lub meta-gradient<br/>raz, drogo] -->|poprawia| R[Reguła: mała wspólna sieć<br/>kilka tys. parametrów]
  R -->|steruje| N[Sieć zadaniowa<br/>start: kilka neuronów]
  N -->|lokalne sygnały:<br/>aktywność, zaskoczenie, wiek| R
  N -->|wynik na nowym zadaniu<br/>po K przykładach| E
```

- **Reguła** dostaje tylko lokalne sygnały: aktywność przed i po synapsie, wagę, wiek połączenia oraz globalny sygnał zaskoczenia lub nagrody (jak dopamina). Zwraca zmianę wagi i decyzje strukturalne: dodaj połączenie, rozdziel neuron, usuń neuron.
- **Pętla zewnętrzna** (ES, np. biblioteka evosax w JAX na RTX 5090) ocenia regułę po tym, jak szybko sieć zbudowana od zera uczy się **nowych** zadań i czy pamięta stare.
- **Rozkład zadań** jest kluczowy, bo to on zastępuje ewolucję. Zacznij od proceduralnych rodzin: klasyfikacja nowych symboli z kilku przykładów, małe sekwencje ABA/ABB z Twoich pierwszych notatek, proste siatki w stylu ARC, przełączniki z B57–B60. Rodziny zadań testowych muszą być rozłączne z treningowymi.
- **Punkty odniesienia o tej samej liczbie parametrów:** ta sama sieć z Adamem od zera, MAML, mały Transformer meta-uczony w kontekście, kNN.
- **Kryterium sukcesu:** mniej przykładów do 90% na rodzinach zadań spoza meta-treningu i brak spadku na starych zadaniach.
- **Kryterium porzucenia:** jeśli po ustalonym budżecie GPU reguła ze wzrostem nie wygrywa z regułą bez wzrostu, wzrost odpada. Wtedy wiesz to na pewno, a nie „chyba”.

### Kierunek B, architektura „hipokamp + kora”

- Szybki magazyn zapisuje pojedyncze doświadczenia od jednego pokazu (masz to już w B67 jako odczyt historii i kopiowanie).
- Powolna sieć uczy się z powtórek w „przerwach”. Nowe neurony dodaje się albo odnawia, gdy rośnie zaskoczenie, a nieużywane się odnawia, jak w continual backpropagation.
- Test: sekwencja zadań bez granic z benchmarku Dohare i in. oraz Twoje testy faktów w rozmowie. Miara: nauka po jednym pokazie, pamięć po 100 kolejnych zadaniach, koszt na krok.
- To naturalny dom dla neuroplastyczności: struktura rośnie przy konsolidacji, a nie przy każdym przykładzie.

### Kierunek C, zewnętrzny sprawdzian: ARC-AGI i BabyLM

- **ARC-AGI** dokładnie mierzy „naucz się nowego zadania z 2–4 przykładów”, ma publiczne rankingi i małe modele są tam konkurencyjne.
- **BabyLM** mierzy język przy budżecie dziecka (10 lub 100 mln słów).
- Zamiast własnych egzaminów, które po jednym użyciu stają się powtórką, kierunki A i B mierz na jednym z nich. Koniec z porównywaniem do samego siebie.

## Zasady, które przerwą kręcenie się w kółko

1. **Jeden zewnętrzny sprawdzian i stały budżet** (FLOP-y, przykłady, czas GPU) dla wszystkich wariantów.
2. **Najsilniejszy prosty punkt odniesienia przed własnym pomysłem.** Jeśli kNN, licznik albo Adam robi to samo, eksperyment kończy się w jeden dzień.
3. **Żadnych ręcznie zaprojektowanych mechanizmów w pętli wewnętrznej.** Człowiek projektuje tylko przestrzeń, w której szuka się reguły, i rozkład zadań.
4. **Wyłączanie po kolei** każdej części (wzrost, plastyczność, pamięć) na zadaniach spoza meta-treningu.
5. **Test skrótu przed testem rozumowania.** Jak w B68: sprawdź, czy prosta heurystyka nie daje tego samego wyniku.

## Pierwsze dwa tygodnie, konkretnie

| Dni | Zadanie | Wynik |
|---|---|---|
| 1–2 | Generator 50 rodzin zadań, podział na meta-trening, walidację i test | Rozkład zadań i 4 punkty odniesienia |
| 3–5 | Reguła bez wzrostu: plastyczność Hebba z neuromodulacją, ES w JAX | Czy reguła bije Adama w nauce od kilku przykładów |
| 6–8 | Ta sama reguła z decyzjami: dodaj, rozdziel, usuń neuron (w stylu NDP) | Czy wzrost coś daje przy tym samym limicie synaps |
| 9–11 | Sekwencja 100 zadań bez granic | Pamięć, utrata plastyczności, porównanie z continual backprop |
| 12–14 | Przeniesienie najlepszej reguły na mały podzbiór ARC-AGI-1 | Pierwszy wynik na zewnętrznym sprawdzianie |

## Ograniczenia tego przeglądu

- Opieram się na streszczeniach i fragmentach prac z wyszukiwania. Pełnych tabel wyników nie czytałem.
- Wyniki Titans, Hope, Monty i części prac o sieciach samoorganizujących się pochodzą od autorów, bez niezależnych powtórzeń.
- Prace z 2026 r. (np. FlowGenesis, krytyka MLC, ICLR 2026) są nowe i mogą jeszcze się zmienić.
