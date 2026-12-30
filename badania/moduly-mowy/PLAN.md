# Czy w sieci sam wykształca się „obszar mowy”? (mały dowód na Macu)

Spisane PRZED uruchomieniem głównego eksperymentu.

## Pytanie
Czy jedna sieć rekurencyjna (144 neurony na siatce 12×12), ucząca się naraz 4 różnych zadań,
sama wykształci osobną grupę neuronów do „języka”, gdy długie połączenia są drogie?

## Zadania (jedna sieć, wspólne wejście i wyjście)
1. **Język**: zdania z mini-gramatyki ze zgodą liczby („the cat that the dogs see runs .”).
   Uczenie: przewidywanie następnego słowa. Miara: poprawna liczba czasownika głównego po wtrąceniu.
2. **Liczby**: d1, pauza, d2, pauza, GO → (d1+d2) mod 10.
3. **Przestrzeń**: pozycja P0–P7, pauza, GO → pozycja przeciwna.
4. **Sekwencja**: trzy symbole, GO → te same w odwrotnej kolejności.

## Warunki (każdy 5 ziaren, ten sam budżet kroków)
- **brak**: bez kary,
- **L1**: kara za siłę połączeń, bez odległości (kontrola: sama rzadkość),
- **przestrzeń**: kara za siłę × odległość na siatce (koszt „kabli” jak w mózgu).
Siła kary taka sama w L1 i przestrzeni (odległość znormalizowana do średniej 1).
Siłę kary dobieram w pilocie tylko po dokładności (największa, przy której wszystkie zadania ≥ 90%),
nie po wynikach modułowości.

## Miary
- Dokładność na każdym zadaniu.
- Ważność neuronu dla zadania: wzrost straty po wyłączeniu tego jednego neuronu.
- Grupa zadania = 20 neuronów najważniejszych dla niego. Wyłączam całą grupę i mierzę spadek na wszystkich zadaniach.
- **Specyficzność** = średni spadek zadania „własnego” − średni spadek pozostałych (w p.p.).
- **Zwartość** = średnia odległość między neuronami grupy / ta sama dla losowych 20 neuronów (<1 = skupione w jednym miejscu).
- Nakładanie się grup (Jaccard): ile neuronów język dzieli z innymi zadaniami.

## Kryterium sukcesu (dla grupy „język”)
Wynik pozytywny, jeśli w warunku **przestrzeń**:
1. specyficzność języka jest większa niż w L1 i w „brak” w co najmniej 4 z 5 ziaren, oraz
2. zwartość grupy języka < 0,7 (skupiony obszar), a w L1 i „brak” nie.

## Kryterium porażki
Jeśli przestrzeń nie bije L1 w specyficzności w ≥4/5 ziaren, to w tej skali koszt połączeń
**nie** tworzy obszaru mowy, a ewentualne moduły biorą się z samej rzadkości lub z budowy zadań.
Najwyżej dwie poprawki po porażce, potem wniosek.

---
## Wynik próby 1 (Mac, 5 ziaren × 4 warunki) — PORAŻKA wg kryterium
Specyficzność języka (p.p.): brak 45,5 · L1 14,8 · L1 słabe 18,8 · przestrzeń 4,4 (śr.).
Przestrzeń nie bije L1 ani „brak” (1/5 i 0/5 ziaren). Zwartość grupy języka w przestrzeni 0,88 (próg 0,7).
Modułowość wag Q rośnie z samą rzadkością (L1 ≈ 0,51, przestrzeń ≈ 0,53), nie z odległością.

## Poprawka 1 (z 2 dozwolonych), spisana przed uruchomieniem
Podejrzenie: w próbie 1 każde wejście docierało do każdego neuronu za darmo, więc nic nie wiązało
języka z miejscem. W mózgu słuch wchodzi w jedno miejsce kory. Zmiana: każda modalność ma punkt wejścia
na brzegu siatki (język góra, liczby prawo, przestrzeń dół, sekwencje lewo), koszt obejmuje też wagi wejścia
i wyjścia (odległość od punktu modalności). Tokeny wspólne (GO, pauza, wskazówka zadania) mają koszt jednolity.
To celowy „wrodzony szkielet”, a pytanie brzmi: czy przetwarzanie języka zostaje lokalnie i czy są neurony wspólne.
Dodatkowa miara bez wybierania neuronów: wyłączanie każdej łaty 3×3; dla języka najgorsza łata, spadek języka vs innych.
Kryteria sukcesu jak wyżej, plus: najgorsza łata języka psuje język ≥ 20 p.p. bardziej niż inne zadania w ≥4/5 ziaren
w „przestrzeni”, a w L1 nie. 10 ziaren na warunek (5090).

### Poprawka 1, pierwsze uruchomienie (λ = 3e-4): NIEWAŻNE jako test
Kara obejmuje teraz też wejścia i wyjścia, więc przy tej samej λ jest silniejsza. Zadanie „liczby” nie nauczyło się
w L1 (≈11%, 10/10 ziaren) i w większości „przestrzeni” (śr. 39%). To łamie warunek z planu (wszystkie zadania ≥ 90%)
i zawyża specyficzność. Sygnał wart sprawdzenia: zwartość języka 0,59 w „przestrzeni” (<0,7 w 9/10), w L1 i „brak” ≈1,0.
Ponowny dobór λ (tylko po dokładności): największa λ z {3e-5, 1e-4}, przy której L1 i „przestrzeń” mają wszystkie zadania ≥ 90%.
Potem 10 ziaren. To nadal poprawka 1 (kalibracja), nie nowy pomysł.
Kalibracja: przy 8000 kroków nawet λ=3e-5 blokuje „liczby” w L1. Przy 20 000 kroków λ ∈ {1e-5, 3e-5} daje wszystkie zadania ≥ 98%
w L1 i „przestrzeni” (3 ziarna). Wybrane: λ = 3e-5, 20 000 kroków, 10 ziaren, warunki brak / L1 / przestrzeń. Kryteria bez zmian.

## Wynik poprawki 1 (5090, λ=3e-5, 20 000 kroków, 10 ziaren) — według kryteriów: NIE ZALICZONE
| warunek | spec. języka | zwartość języka | łata języka: spadek języka / innych |
|---|---|---|---|
| brak | 61,8 ± 11,0 | 1,00 | 76,3 / 6,0 |
| L1 | 30,6 ± 11,9 | 0,99 | 100,0 / 31,2 |
| przestrzeń | 51,7 ± 8,3 | 0,76 | 99,5 / 17,5 |
- spec.: przestrzeń > L1 w 10/10, ale > brak tylko w 3/10 → kryterium 1 niespełnione.
- zwartość < 0,7: przestrzeń 2/10 (L1 i brak 0/10) → kryterium 2 niespełnione, choć przestrzeń jest wyraźnie bardziej skupiona (0,76 vs ≈1,0).
- łata ≥20 p.p.: przestrzeń 10/10, ale L1 też 9/10 → kryterium 3 niespełnione.
Wniosek: osobna funkcjonalnie grupa języka powstaje już bez żadnej kary (wiele zadań + osobne tokeny wejścia).
Koszt przestrzenny decyduje głównie, GDZIE ona leży (przy wejściu języka, mapy.png), a nie CZY powstaje.
Pozostała 1 poprawka. Kandydat: wspólne tokeny wejścia dla zadań, żeby rozdział nie był podany z góry.

## Poprawka 2 (ostatnia), spisana przed uruchomieniem
Zmiana: wszystkie zadania dzielą te same 20 tokenów (np. ten sam token to raz cyfra, raz pozycja, raz słowo),
wszystkie tokeny wchodzą jednym „uchem” (środek górnej krawędzi), wszystkie wyjścia wychodzą „ustami” (środek dolnej).
Wskazówka zadania (4 sygnały) zostaje, bez kosztu przestrzennego. Rozdział języka nie jest już podany przez wejścia.
Ustawienia bez zmian: λ = 3e-5, 20 000 kroków, 10 ziaren, brak / L1 / przestrzeń. Warunek ważności: wszystkie zadania ≥ 90%.
Kryteria:
1. Czy w ogóle powstaje osobna grupa języka: spec. języka ≥ 20 p.p. i łata języka selektywna ≥ 20 p.p. w ≥ 8/10 ziaren (osobno dla każdego warunku).
2. Czy koszt długości ją skupia: zwartość języka w przestrzeni niższa niż w L1 i w „brak” w ≥ 8/10 sparowanych ziaren.
Bez dalszych poprawek po tym teście; wynik raportuję taki, jaki wyjdzie.
Poprawka 2, 1. uruchomienie NIEWAŻNE: błąd w kodzie (podmiana listy czasowników zmieniła też generator zdań,
czasowniki dostały numery rzeczowników/pozycji, więc zgoda liczby zniknęła z danych; język 0% w 30/30 sieci).
Naprawione bez zmiany ustawień i kryteriów; ponowne uruchomienie.

## Wynik poprawki 2 (wspólne tokeny, jedno „ucho”; 30 sieci, ważne: dokładność ≥ 0,89 wszędzie, 28/30 ≥ 0,94)
| warunek | spec. języka | zwartość języka | łata języka: spadek języka / innych |
|---|---|---|---|
| brak | −31,0 ± 13,1 | 0,96 | 31,5 / 15,8 |
| L1 | −14,7 ± 20,8 | 0,96 | 59,7 / 28,4 |
| przestrzeń | −17,5 ± 26,0 | 0,85 | 61,7 / 30,0 |
- Kryterium 1 (osobna grupa języka): NIE — 0/10, 0/10, 1/10. Specyficzność ujemna: neurony najważniejsze dla języka
  psują bardziej inne zadania niż język, czyli język korzysta ze wspólnej maszynerii.
- Kryterium 2 (skupienie przez koszt długości): TAK — przestrzeń bardziej zwarta niż L1 i „brak” w 9/10, ale tak samo dla
  wszystkich zadań (0,78–0,85), więc to ogólne skupienie, nie „obszar mowy”.
## Wniosek końcowy małej skali (144 neurony)
Osobna podsieć języka powstaje sama tylko wtedy, gdy język ma własne wejście (poprawka 1). Gdy wszystko wchodzi jednym
kanałem, mały język z tej gramatyki dzieli neurony z innymi zadaniami. Koszt długości połączeń wyznacza, GDZIE coś leży,
nie tworzy podziału sam z siebie. Otwarte: czy podział pojawi się przy trudniejszym języku i większej sieci (presja pojemności).

---
# ETAP SKALI (skala.py) — rejestracja przed wynikami, 2026-12-29
Pytanie: czy przy TRUDNIEJSZYM języku i WIĘKSZEJ sieci, przy wspólnym wejściu („jedno ucho, jedne usta”, te same
numery tokenów dla wszystkich zadań), powstaje osobny obszar języka? Dodatkowo: ile neuronów musi być aktywnych.
Dane (dane_raport.txt): gramatyka 62 słów, zgodność podmiot–czasownik przez wyrażenia przyimkowe i wtrącenia
podmiotowe/dopełnieniowe do głębokości 2; 200 tys. unikalnych zdań treningowych; test = 2000 zdań z 16 odłożonymi
parami podmiot–czasownik (0 zdań wspólnych). Parser sprawdza zgodność. Liczby: (a+b+c) mod 10, przestrzeń: start + 2–4 ruchy,
sekwencja: odwróć 4 symbole; w każdym 10% kombinacji odłożone do testu, 0 wspólnych wejść.
Miara języka: masa prawdopodobieństwa na czasownikach właściwej liczby > niewłaściwej, w miejscu czasownika głównego.
Rozmiary: 144 (12×12), 1024 (32×32), 10 000 (100×100). Warunki: brak, L1, przestrzeń, przestrzeń+rzadkość (kara λa·średnia|h|).
Ważność neuronów: atrybucja −Σ h·dL/dh (walidowana korelacją Spearmana z prawdziwym wyłączaniem 100 neuronów).
Grupa = 14% neuronów najważniejszych dla zadania. Łaty: bok = side/4 (~6% neuronów), 100 położeń.
Kalibracja (tylko po dokładności, ziarno 0, 30 tys. kroków): największe λ (wiring), przy którym każde zadanie ≥ brak − 3 p.p.;
L1 dostaje to samo λ. λa: największe z {0.03, 0.1, 0.3} przy tym samym kryterium. Rozmiar jest WAŻNY do analizy tylko,
gdy „brak” osiąga ≥ 0,90 na wszystkich 4 zadaniach testowych (inaczej: zbyt mała pojemność, raportuję osobno).
Kryteria:
 S1 (obszar języka przy skali): przy 10 000, w warunku przestrzeń: spec. języka ≥ 20 p.p. ORAZ selektywność łaty ≥ 20 p.p.
    w ≥ 2/3 ziaren. Dodatkowo raportuję trend spec. języka 144 → 1024 → 10 000 (bez progu).
 S2 (oszczędna aktywność): w warunku przestrzeń+rzadkość odsetek |h|>0,1 ≤ 10% ORAZ każde zadanie ≥ przestrzeń − 3 p.p.
    (średnio po ziarnach), dla rozmiaru 10 000.
Ziarna: 144 → 10, 1024 → 5, 10 000 → 3. Bez dalszych poprawek po wyniku; każda zmiana = nowy etap z nową rejestracją.
ZMIANA PRZED WYNIKAMI GŁÓWNYMI (po kalibracji, bez analizy obszarów): test „liczb” na odłożonych trójkach był loterią
(te same ustawienia: 6%–99%, nagłe „załapanie”). Nowy test liczb: wszystkie trójki, ale 3/27 wzorców przerw nigdy nie
widziane w treningu. Kalibracja 144/1024 powtórzona na nowych danych. Dla 10 000: krok uczenia 1e-4 (1e-3 i 3e-4 nie uczyły się
wcale w 8 tys. kroków; 1e-4: język 100% po 2 tys.), kalibracja λ ∈ {3e-6, 1e-5, 3e-5}, 15 tys. kroków (sieć zbiega szybciej).
ZMIANA 2 PRZED WYNIKAMI GŁÓWNYMI: (a+b+c) mod 10 było loterią także przy nowym teście (uczenie, nie uogólnianie: 10% przez
18 tys. kroków, potem nagły skok w części sieci). Wracam do (a+b) mod 10 z przerwami 0–3 (uczyło się niezawodnie w małej skali);
test = 3 z 16 wzorców przerw nigdy niewidziane. Kalibracja od nowa.
ODSTĘPSTWO OD METODY (po pierwszych analizach 144, przed jakimkolwiek wynikiem 1024/10k): atrybucja nie przeszła własnej
kontroli w wytrenowanych sieciach (Spearman z prawdziwym wyłączaniem 0,04–0,62; w nietrenowanych ~0,9). Grupy i spec.
liczę więc PRAWDZIWYM wyłączaniem każdego neuronu osobno (reanaliza.py, jak w etapach małej skali; 400 zdań + 3×200 przykładów),
grupa = 14% neuronów. Mapy łat (niezależne od atrybucji) bez zmian. Kryteria S1/S2 bez zmian.
KALIBRACJA (wyniki): 144: λ=3e-5, λa=0,3 (47% aktywnych). 1024: λ=3e-5 (górna granica siatki), λa=0,3. 10 000 (15 tys. kroków,
1 ziarno): wszystkie λ przechodzą względem „brak” (brak: przestrzeń 0,855!) -> λ=3e-5; λa=0,3 przeniesione z mniejszych rozmiarów
(kara na średnią |h| nie zależy od rozmiaru). Bo „brak” przy 10k po 15 tys. kroków był niedouczony, główny przebieg 10k = 30 tys.
kroków, jak pozostałe rozmiary (lr 1e-4).

---
# TEST 1: NOWE ZADANIE BEZ ZAPOMINANIA (ciagla.py) — rejestracja przed wynikami
Sieci z etapu skali (1024: 5 ziaren × 4 warunki; dodatkowo 144: 10 ziaren). Nowe 5. zadanie: (a−b) mod 10 na tych samych
cyfrach i formacie co dodawanie (najmocniejsza kolizja), nowa wskazówka zadania, test = 3 odłożone wzorce przerw.
Faza 2: 5000 kroków TYLKO nowego zadania (świeży Adam, ten sam lr i kary co warunek). Odniesienie: brak+powtórki (nowe + stare).
Miary: spadek starych 4 zadań (p.p., średnia) po fazie 2; dokładność nowego; kroki do 90% na nowym.
 C1: przestrzeń+rzadkość zapomina mniej niż brak w ≥4/5 sparowanych ziaren (1024) ORAZ średni spadek ≤ 70% spadku „brak”.
 C2: nowe zadanie w przestrzeń+rzadkość ≥ brak − 5 p.p.
 Kontrola: przed fazą 2 nowe zadanie ≈ losowe (~10%).
WYNIK TESTU 1: C1 NIE (oszczędna zapomina WIĘCEJ). Spadek starych po 5000 kroków nowego zadania, 1024: brak 27,0;
L1 75,6; przestrzeń 76,3; przestrzeń+rzadkość 75,2; brak+powtórki −0,7. 144: brak 63,5; pozostałe ~75; powtórki −0,4.
C2 TAK (nowe 1,000 vs 0,997). Kontrola: przed fazą 2 nowe ≈ 10%. Większa sieć bez kar zapomina mniej (63 -> 27).
Dodatkowo (nierejestrowane): faza 2 bez kar, żeby oddzielić „reprezentację rzadką” od „kara sprząta nieużywane połączenia”.

TEST 2 (rejestracja przed wynikami): nauka nowego słowa z 1 przykładu przez szybkie wagi Hebba.
Epizod: 3 nowe słowa (losowy wektor wejściowy w każdym epizodzie), każde raz w zdaniu „THE w V(liczba) .”,
kolejność losowa. Potem RESET stanu h (zostają tylko szybkie wagi). Pytanie: „THE w NEAR THE atraktor GO” ->
liczba w (atraktor losowej liczby, 50% niezgodny). Sieć N=256, 5 ziaren, plastyczna (Miconi: W + α⊙Hebb, η uczone)
vs ta sama bez plastyczności. Test na nowych losowych słowach.
P1: plastyczna ≥80% w ≥4/5 ziaren ORAZ nieplastyczna ≤60%.
Kontrola P1: plastyczna pytana o słowo NIE pokazane w epizodzie -> ≈50% (inaczej to skrót, nie pamięć).
P2: klasyczna sieć (uczona na znanych rzeczownikach) + gradientowe douczanie wektora nowego słowa (lub wszystkich wag)
na tych samych 3 zdaniach przez k ∈ {1,3,10,30,100} kroków, lr z siatki {0.01,0.03,0.1,0.3} (najlepszy dla k).
Raport: k potrzebne do dorównania plastycznej. „Przewaga jednego przykładu” = gradient przy k=1 < plastyczna −10 pp.
Dodatkowo (opis): pojemność 1/3/5/8 słów przy uczeniu na 3.
ZMIANA T2 (przed wynikami, po teście dymnym): przy 3 słowach sieć nauczyła się skrótu „podaj większościową liczbę
w epizodzie” (słowo niepokazane = 75% = dokładnie wynik tego skrótu). Teraz 4 słowa, zawsze 2 poj. + 2 mn.,
więc skrót daje 50%. Pojemność: 2/4/6/8 słów. Progi P1/P2 bez zmian.

TEST 3 (rejestracja przed wynikami): „sen” = przepisanie szybkiej pamięci do trwałej.
Sieci plastyczne z Testu 2 (N=256, 5 ziaren). Strumień: 6 epizodów × 4 nowe słowa (2 poj. + 2 mn.) = 24 słowa,
każde pokazane RAZ. Na końcu pytania o wszystkie 24 (4 losowe atraktory na słowo).
A „tylko szybka pamięć”: szybkie wagi płyną przez wszystkie epizody, bez snu.
B „sen”: po każdym epizodzie sieć sama odpytuje swoją szybką pamięć (pseudo-etykiety, bez prawdziwych odpowiedzi),
  potem 30 kroków Adam (lr 0.1) na trwałej poprawce wektora każdego słowa; szybkie wagi czyszczone. Test bez szybkich wag.
C „sen do wag sieci”: jak B, ale zmieniane są wspólne wagi sieci (W, Win, b, Wout), lr 1e-3, 32 strumienie.
D „wyrocznia”: jak B, ale z prawdziwymi etykietami (górna granica).
Q1: B ≥90% na wszystkich 24 słowach w ≥4/5 ziaren ORAZ A ≤70%.
Q2: |B − D| ≤ 3 pp (sen z własnej pamięci tak dobry jak z prawdy).
C opisowo: czy wspólne wagi zapominają stare epizody (wiek słowa vs trafność).

TEST 4 (rejestracja przed wynikami): rodzenie / umieranie neuronów vs stały rozmiar.
Siatka 16×16 (256 miejsc), te same 4 zadania, bez kar (λ=0), 30k kroków, lr 2e-3, 5 ziaren. Maska „żywych” neuronów.
stala64: 64 losowe żywe przez cały czas. stala256: wszystkie (górna granica).
wzrost: start 16, co 1500 kroków +8 świeżych, aż 64 (krok 9000).
przycinanie: start 256, od kroku 3000 co 1500 kroków usuwa najmniej ważne (aktywność × siła wyjść), aż 64 w kroku 15000.
rotacja: 64 żywe, co 2000 kroków 4 najsłabsze umierają, 4 nowe rodzą się ze świeżymi wagami.
Koszt treningu = Σ po krokach (żywe² + żywe·V) (operacje synaptyczne).
G1: wzrost ≥ stala64 − 2 pp (średnia 4 zadań) w ≥4/5 ziaren przy koszcie ≤75% kosztu stala64.
G2: przycinanie ≥ stala64 + 2 pp średnio ORAZ lepsze w ≥4/5 ziaren.
G3 (opis): rotacja nie gorsza niż stala64 − 1 pp.
Ważność: stala256 ≥ 0,90. Jeśli stala64 ≥ 0,97 (sufit), powtarzam wszystko z celem 32 zamiast 64 (start wzrostu 8, +4).

WYNIK KONTROLI T1 bez kar w fazie 2 (dodatkowa): 144: brak 62,1; L1 71,9; przestrzeń 67,1; rzadka 70,3; powtórki −0,2.
1024: brak 27,0; L1 68,4; przestrzeń 67,7; rzadka 72,3. Kary w fazie 2 dodają tylko kilka pp; główna przyczyna to
reprezentacja wyuczona z karami (wszystkie zadania na tych samych nielicznych neuronach).

WYNIK TESTU 2 (5 ziaren): plastyczna 99,9% we wszystkich 5; zwykła 49–51%; słowo niepokazane 49–51% (kontrola OK).
P1 TAK. Pojemność (uczona na 4): 2→100%, 6→98%, 8→93%.
P2 NIE: klasyczna + 1 krok Adama na wektorze słowa (lr 0.3) = 100%; douczanie wszystkich wag po 1 kroku ≈ 50%.
Przewaga plastycznej = nauka w trakcie czytania bez gradientu, nie mniejsza liczba przykładów.

WYNIK TESTU 3 (5 ziaren, 24 słowa): A tylko szybka pamięć: najstarsze epizody ~50%, ostatni ~99%, średnio ~67% (≤70%).
B sen: ~99,9% na wszystkich 24, pseudo-etykiety trafne w ~99,9%. D wyrocznia 100%. Q1 TAK, Q2 TAK.
C sen do wspólnych wag: zapomina stare epizody (najstarszy ~45–57%, ostatni ~76–89%), zgodnie z Testem 1.

TEST 5 (rejestracja przed wynikami głównymi): impulsy LIF vs tanh. Siatka 16×16, 4 zadania, bez kar, 30k kroków,
lr 2e-3, 5 ziaren. Neurony LIF: uczony zanik membrany, miękki reset, gradient zastępczy, odczyt z tempa impulsów.
Ustawienie startu wybrane w krótkich próbach (1 ziarno, 1500 kroków, tylko trafność): wejście ×8, próg 1, rekurencja ×1.
Warunki: tanh, lif1 (1 podkrok na token), lif4 (4 podkroki), lif1 z karą za impulsy (λ=0,5, opisowo).
Energia: model 45 nm float32 (MAC 4,6 pJ, AC 0,9 pJ): tanh = N²+N·V MAC na krok; LIF = impulsy×(N+V) AC + N MAC/podkrok.
I1: lif1 lub lif4 ≥ tanh − 5 pp (średnia 4 zadań) w ≥4/5 ziaren.
I2: ten wariant zużywa ≤20% energii tanh na krok. Zastrzeżenie: oszczędność dotyczy sprzętu zdarzeniowego, nie GPU.

TEST 6 (rejestracja): czy „łatka mowy” to tylko słownik. Nowe dane: zadania niejęzykowe zapisane w 5 „czcionkach”
(id = 12·c + symbol, c losowe na przykład, odpowiedź w tej samej czcionce), więc ids 0–59 dzielą język i inne zadania
na wejściu i na wyjściu. Te same odłożone kombinacje testowe. 1024 neurony, 4 warunki, 5 ziaren, te same λ i kroki co
etap skali, grupy z prawdziwych lezji (reanaliza).
Wynik „słownikowy”: selektywność łatki przestrzeni < połowa poprzedniej (18,6 → <9,3).
Wynik „prawdziwy moduł”: spec mowy ≥20 pp ORAZ łatka ≥20 pp w ≥3/5 ziaren.

WYNIK TESTU 4 (5 ziaren, średnia 4 zadań): stala64 0,955; stala256 0,979 (ważność OK; brak sufitu, 0,955 < 0,97);
wzrost 0,973 (koszt 0,84 stala64); przycinanie 0,986 (koszt 3,32); rotacja 0,961 (koszt 1,00).
G1 NIE: trafność wzrostu ≥ stala64 − 2 pp we wszystkich 5 ziarnach (nawet lepsza), ale koszt 0,84 > 0,75.
G2 TAK: przycinanie +3,1 pp średnio, lepsze w 4/5 ziaren. G3 TAK: rotacja +0,6 pp.
UWAGA T5: pierwszy przebieg LIF na GPU poszedł bez ustawień startu (zmienne środowiska nie trafiły do tmux), więc
nie uczył się (≈22%). Odłożony do impulsy/zle_bez_ustawien/, powtórzony z ustawieniami w poleceniu. tanh ważny.

WYNIK TESTU 5 (5 ziaren, 30k kroków): tanh 0,994 (aktywne 98%, 376,8 nJ/krok); lif1 0,981 (impulsy 18,6% neuronów
na krok, 14,9 nJ = 4,0% tanh); lif1+kara 0,978 (4,2%, 4,3 nJ = 1,1% tanh). I1 TAK (5/5 ziaren ≥ tanh − 5 pp).
I2 TAK. lif4: opisowo, dopisany po zakończeniu. Energia to szacunek dla sprzętu zdarzeniowego, nie pomiar.

WYNIK TESTU 6 (1024, wspólne ids): łatka mowy przestrzeń −19,0±18,0 (wcześniej 18,6±34,4) → < 9,3: wynik
„SŁOWNIKOWY”. Spec mowy we wszystkich warunkach −39…−44, „prawdziwy moduł” 0/5. Ważność: brak 5/5 ważne;
w przestrzeni i rzadkiej zadanie przestrzeń bywa < 0,90 (2/5 i 1/5 ważne), więc te liczby mniej pewne.
Wniosek: wcześniejsze łatki „mowy” przy uchu i ustach to obsługa słów wyłącznie językowych, nie obszar języka.

T5 lif4 (opis): 0,987, impulsy 17%, 54,9 nJ/krok = 14,6% tanh.

WYNIK ETAPU SKALI (grupy z prawdziwych lezji, 10k: 3 ziarna, wszystkie „brak” ważne 3/3):
S1 NIE: 10k przestrzeń spec mowy −35,6±0,3, łatka 20,4±4,6; 0/3 ziaren spełnia oba progi.
S2 TAK: 10k rzadka aktywne 6,6%, dokładność różni się od przestrzeni o +0,0 / +0,0 / −0,7 / +0,1 pp.
Trend spec mowy 144→1024→10k: brak −38→−31→−27; przestrzeń −27→−38→−36; rzadka −44→−38→−35; bez wyraźnego
wzrostu ku dodatnim. Łatki rosną z rozmiarem (rzadka 10k: 28 pp), ale Test 6 pokazał, że to efekt słownika.
