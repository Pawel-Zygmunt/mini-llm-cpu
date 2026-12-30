# Sieć złożona na prawdziwym tekście (rejestracja przed wynikami)

Cel: złożyć to, co działało w testach 1–6 (impulsy LIF + kara za odpalanie, szybkie wagi Hebba, przycinanie)
i sprawdzić na prawdziwym tekście (TinyStories V2, angielskie bajki), porównując z klasyczną siecią i transformerem.

## Dane
- Trening: pierwsze 60 mln znaków TinyStoriesV2-GPT4-train (≈ 12 mln słów), JEDEN przebieg (bez powtórek).
- Walidacja: pierwsze 1 mln znaków pliku valid (osobne bajki).
- Znaki: 95 najczęstszych + znak końca bajki + „inny”. Miara: bity na znak (BPC), mniej = lepiej.

## Warianty (2 ziarna, ten sam strumień danych, 32 strumienie × okna po 128 znaków, Adam, lr z kosinusem do 10%)
| nazwa | co | rozmiar końcowy |
|---|---|---|
| tanh | klasyczna sieć rekurencyjna | 1024 |
| transformer | 3 warstwy, d=192, kontekst 128 (≈ ta sama liczba parametrów) | – |
| lif | impulsy (ustawienia z Testu 5: wejście ×8, próg 1) | 1024 |
| lif_hebb | impulsy + szybkie wagi Hebba (ślad współodpalania, η i α uczone) | 1024 |
| lif_hebb_kara | jak wyżej + kara za odpalanie λ=0,5 | 1024 |
| zlozona | lif_hebb_kara + przycinanie 2048 → 1024 (od 5% do 35% nauki) | 1024 |

Szybkie wagi liczone dokładnie, ale bez macierzy N×N w każdym kroku (równoważna postać „liniowej uwagi”
w obrębie okna + przenoszona macierz z poprzednich okien, bez gradientu przez granicę okna).

## Energia na znak (model 45 nm float32: MAC 4,6 pJ, AC 0,9 pJ; szacunek dla sprzętu zdarzeniowego)
- tanh: N² + N·V MAC. Transformer: 12·L·d² + 2·L·kontekst·d + d·V MAC.
- LIF: impulsy × (N + V) AC + N MAC (membrana). Hebb: odczyt impulsy × N AC, zapis impulsy_t−1 × impulsy_t AC,
  zanik liczony leniwie (N MAC na krok na księgowanie).

## Kryteria
- Z1 (działa): zlozona BPC po 60 mln znaków ≤ tanh + 0,10 (w obu ziarnach).
- Z2 (mało danych): zlozona BPC po 10 mln znaków ≤ transformer po 10 mln.
- Z3 (energia): zlozona energia/znak ≤ 10% tanh ORAZ ≤ 10% transformera.
- Z4 (pamięć w locie): nowe, wymyślone imię wstawione do bajki; bity na znak imienia (bez pierwszej litery)
  przy powtórzeniu > 128 znaków od poprzedniego: lif_hebb niższe od lif o ≥ 0,3 bita ORAZ niższe od transformera.
- Opisowo: krzywe BPC (1, 3, 10, 30, 60 mln znaków), próbki tekstu, aktywność, η.

## Czego to NIE sprawdza
- „Snu” (przepisywania pamięci do trwałej): na tekście znakowym nie ma jeszcze haseł słów; to etap 2.
- Rozmowy: model tylko dokańcza bajki.

## Uwagi przed wynikami (po teście dymnym, przed głównym przebiegiem)
- W 60M znaków treningu występują tylko 93 różne znaki, więc słownik ma 95 pozycji (93 znaki + koniec bajki + „inny”), nie 98. Pokrycie 100%.
- Test imion: 400 bajek z części walidacji po pierwszym 1M znaków, wymyślone imiona typu „Toneka” (spółgłoska+samogłoska ×3), nieobecne w słowach treningu.
- `zlozona` ma 4,59M parametrów na starcie (N=2048), po przycięciu żywych jest tyle co w `lif` (~1,25M); martwe wagi zostają w pamięci, ale nie są liczone w energii.
- Prędkość (500 kroków, sam na karcie): tanh 25 s, transformer 27 s, lif 51 s, lif_hebb 209 s. Pętla po krokach czasu w Pythonie, bez kompilacji (brak Python.h na serwerze dla tritona).
- Uruchomienie: 4 łańcuchy równolegle w tmux (zl_a..zl_d), każdy wariant jako osobny proces.
- ZMIANA (przyspieszenie, przed wynikami głównymi): cały krok treningu (przód, gradient, Adam) nagrany jako CUDA graph i odtwarzany. Matematyka bez zmian: test 300k znaków lif_hebb 3,865 vs 3,868 BPC (różnica szumu). Harmonogram lr liczony ręcznie tą samą formułą. Rozgrzewka przed nagraniem jest cofana (wagi, Adam, stan). Na wolnej karcie lif_hebb 46 s zamiast 209 s na 500 kroków. Pierwsze uruchomienie (bez grafu, ok. 25 min, doszło do 1M znaków) przerwane i przeniesione do `stare/wyniki_bez_grafu`, nie wchodzi do wyników. Test imion liczony paczkami po 25 bajek (pamięć karty).

## WYNIKI (60M znaków, 2 ziarna, wszystkie 12 przebiegów bez błędów)
BPC walidacji (ziarno 0/1):
| wariant | 1M | 3M | 10M | 30M | 60M | energia/znak | czas |
|---|---|---|---|---|---|---|---|
| tanh | 2.64/2.64 | 1.94/1.93 | 1.64/1.63 | 1.65/1.60 | 1.272/1.259 | 5.27 µJ | 6 min |
| transformer | 2.78/2.80 | 1.86/1.86 | 1.41/1.40 | 1.18/1.17 | 1.064/1.051 | 6.87 µJ | 3 min |
| lif | 3.04/2.99 | 2.59/2.60 | 2.13/2.17 | 1.87/1.86 | 1.732/1.728 | 0.15 µJ | 8 min |
| lif_hebb | 3.10/2.93 | 2.62/2.56 | 2.16/2.15 | 1.89/1.88 | 1.746/1.743 | 0.31/0.35 µJ | 64 min |
| lif_hebb_kara | 2.68/2.68 | 2.30/2.30 | 1.90/1.92 | 1.66/1.67 | 1.522/1.549 | 0.19 µJ | 64 min |
| zlozona | 2.60/2.56 | 2.21/2.19 | 1.84/1.83 | 1.58/1.57 | 1.455/1.447 | 0.22 µJ | 150 min |
(czasy przy 4 kolejkach naraz na jednej karcie)

- Z1 NIE: zlozona 1.455/1.447 vs tanh+0.10 = 1.372/1.359.
- Z2 NIE: przy 10M zlozona 1.84/1.83 vs transformer 1.41/1.40 (przy 1M zlozona lepsza: 2.60 vs 2.78, ale to nie kryterium).
- Z3 TAK: zlozona 4.1% energii tanh i 3.2% transformera.
- Z4 NIE: żadna sieć (także transformer) nie korzysta z powtórzeń wymyślonego imienia: 6.3–8.4 bitu na literę, bez spadku przy powtórzeniach. Kontrola: transformer na „Lily” płaci ~0 bitów za „ily”, więc pomiar działa; brak kopiowania nowych słów w kontekście przy tej skali.
- Opisowo: sam Hebb nic nie daje (lif 1.73 vs lif_hebb 1.74); kara za impulsy daje −0.21 BPC i −45% energii; przycinanie 2048→1024 daje dalsze −0.08 (ale zlozona startuje z 4x więcej wag rekurencji — zakłócenie). tanh mocno spada pod koniec (1.63→1.27 między 30M a 60M).

# ETAP 2 — przebudowa (pre-rejestracja, przed kodem i wynikami)
Te same dane (60M znaków, jedno przejście), ta sama walidacja, test imion, B=32, okna 128, stan przenoszony między oknami.
Wszystkie warianty: 3 warstwy, d=192, 4 głowy (dk=48), ~1,4M wag (jak transformer), Adam lr 1e-3 z cosinusem (jak transformer), krótki splot przyczynowy (4 znaki) na q,k,v.
Warianty kumulatywne (każdy dokłada jedną zmianę):
1. `hebb_par` — pamięć Hebba z zanikiem (S_t = γS_{t−1} + k vᵀ, γ uczone na głowę), liczona równolegle w oknie; gęste MLP.
2. `delta` — jak 1, ale reguła delta (S_t = S_{t−1} + β k (v − Sᵀk)ᵀ, β uczone z wejścia), liczona równolegle (trójkątny układ równań).
3. `delta_imp` — jak 2, ale MLP impulsowe (aktywność 0/1, zastępczy gradient), kara λ=0,5 za średnią aktywność.
4. `zlozona2` — jak 3 + przycinanie neuronów MLP 1536→768 na warstwę między 5% a 35% treningu (ważność = aktywność × |W1|+|W2|).
Punkt odniesienia: transformer z etapu 1 (te same dane i ocena), 2 ziarna.
Energia (45 nm, MAC 4,6 pJ, AC 0,9 pJ) na znak: na warstwę 4d² MAC projekcje + 3·d·dk MAC pamięć + MLP (gęste 2·d·h MAC; impulsowe d·h MAC + aktywne·d AC) + d·V głowica. Transformer: jak w etapie 1 przy kontekście 128; opisowo także przy kontekście 2048.
Kryteria:
- E1 (jakość): najlepszy z wariantów 1–4 ma BPC po 60M ≤ transformer + 0,10 w obu ziarnach.
- E2 (szybkość treningu): czas 500 kroków w pojedynkę na karcie ≤ 2× transformer, dla każdego z wariantów 1–4.
- E3 (pamięć nowych słów): `delta` ma bity na literę imienia przy powtórce bliskiej (≤128 znaków) niższe o ≥1 bit niż `hebb_par`, w obu ziarnach.
- E4 (impulsy): `delta_imp` BPC ≤ `delta` + 0,05, aktywność MLP ≤ 15%, energia/znak ≤ 75% transformera (kontekst 128), w obu ziarnach.
- E5 (przycinanie): `zlozona2` BPC ≤ `delta_imp` w obu ziarnach.
Uwaga z góry: gęste projekcje q,k,v,o zostają, więc przy krótkim kontekście oszczędność energii będzie dużo mniejsza niż w etapie 1 (tam ~4%); przewaga rośnie z długością kontekstu.
- Pomiar E2 (przed treningiem głównym): 500 kroków samego treningu, CUDA graph dla wszystkich, ta sama paczka, karta wolna. transformer 0,75 s; hebb_par 1,44 s (1,9×); delta 1,74 s (2,3×); delta_imp 1,78 s (2,4×); zlozona2 2,02 s (2,7×). Bez grafu: transformer 3,65 s, warianty 10,2–11,1 s. => E2: tylko hebb_par mieści się w 2×.

## WYNIKI ETAPU 2 (2 ziarna, 8 przebiegów bez błędów, każdy ~2–3 min)
BPC walidacji w strumieniu (stan przenoszony), ziarno 0/1:
| wariant | 1M | 10M | 30M | 60M | energia/znak | aktywność MLP |
|---|---|---|---|---|---|---|
| transformer (etap 1) | 2.78/2.80 | 1.41/1.40 | 1.18/1.17 | 1.064/1.051 | 6.87 µJ (ctx 2048: 17.0) | — |
| hebb_par | 2.15/2.16 | 1.28/1.28 | 1.04/1.03 | **0.921/0.908** | 6.60 µJ | gęste |
| delta | 2.57/2.57 | 1.36/1.36 | 1.16/1.15 | 1.138/1.151 | 6.61 µJ | gęste |
| delta_imp | 2.58/2.76 | 1.58/1.60 | 1.42/1.42 | 1.490/1.490 | 4.58 µJ | 1.7% |
| zlozona2 | 2.60/2.50 | 1.56/1.51 | 1.37/1.34 | 1.434/1.338 | 4.60 µJ | 2.5% |
Dodatkowo (nie pre-rejestrowane, opisowe): BPC osobno na 300 bajkach od zerowego stanu: transformer 1.067/1.055, tanh 1.277/1.265, zlozona(etap1) 1.470/1.453, hebb_par 1.010/0.989, delta 1.98/2.09, delta_imp 2.19/2.28, zlozona2 2.44/2.01.
Kontrola poprawności: ten sam BPC przy liczeniu oknami 128, 16 i 1 znak (stan przenoszony poprawnie).
- E1 TAK: hebb_par 0.921/0.908 ≤ 1.164/1.151 (i lepszy od transformera także od zera na bajkę: 1.00 vs 1.06).
- E2 NIE (tylko hebb_par 1.9× mieści się; delta 2.3×, delta_imp 2.4×, zlozona2 2.7×).
- E3 NIE: delta nie kopiuje imion (blisko 7.62/7.11 vs hebb_par 7.40/6.73).
- E4 NIE: delta_imp +0.35 BPC względem delta (aktywność 1.7% i energia 67% transformera spełnione).
- E5 TAK: zlozona2 1.434/1.338 ≤ delta_imp 1.490/1.490 (ale startuje z 2× szerszym MLP).
Wniosek: reguła delta bez zaniku nauczyła się polegać na stanie nagromadzonym przez wiele bajek — od pustego stanu jest bardzo słaba (stąd bełkot w próbkach). Naprawa na etap 3: zerowanie stanu na granicach bajek w treningu i/lub zanik w regule delta (gated delta).

# ETAP 3 — na bazie hebb_par (pre-rejestracja, przed kodem i wynikami)
Wszystko jak w etapie 2. Nowość „reset”: pamięć (S i bufor splotu) zerowana na znaku końca bajki, w treningu, ocenie i generowaniu (część modelu). Warianty, 2 ziarna:
1. `hebb_reset` — hebb_par + reset.
2. `hebb_imp0` — 1 + impulsowe MLP, bez kary (λ=0).
3. `hebb_imp` — 1 + impulsowe MLP, kara λ=0,1.
4. `zlozona3` — 3 + przycinanie MLP 1536→768 (5–35% treningu).
5. `delta_reset` — delta z etapu 2 + reset (powtórka testu pamięci imion).
Kryteria:
- F1: `hebb_reset` BPC po 60M ≤ transformer − 0,03 w obu ziarnach.
- F2: `hebb_imp` BPC ≤ `hebb_reset` + 0,05, aktywność MLP ≤ 15%, energia ≤ 75% transformera (ctx 128), w obu ziarnach.
- F3: `zlozona3` BPC ≤ `hebb_imp` w obu ziarnach.
- F4: `delta_reset` bity/literę imienia przy bliskiej powtórce ≤ `hebb_reset` − 1,0 w obu ziarnach.
- F5: czas 500 kroków (CUDA graph, sam trening) ≤ 2× transformer (0,75 s) dla 1–4.
Opisowo: BPC od zera na 300 bajkach, próbki tekstu.
- Kontrola resetu (przed treningiem, losowe wagi, pełna precyzja fp32): logp bajki 2–3 z poprzedzającą bajką 1 i bez niej różni się maks. 2e-6 (hebb i delta); bez resetu różnica 1,6–2,0 (kontrola). Okna 128 vs 7 znaków: 3e-6–7e-6 bez impulsów; z impulsami pojedyncze przeskoki progu (maks. 0,04, średnio 5e-5–2e-4).
- Pomiar F5 (500 kroków, graf): hebb_reset 1,59 s (2,1×), hebb_imp0 1,63, hebb_imp 1,63, zlozona3 1,88, delta_reset 1,90 → F5 NIE (wszystkie > 1,50 s).

### Wyniki etapu 3 (60M znaków, ziarno 0/1)
| wariant | BPC 60M | BPC od zera (300 bajek) | energia/znak | aktywność MLP | imiona „blisko” |
|---|---|---|---|---|---|
| transformer (etap 1) | 1,064/1,051 | 1,067/1,055 | 6,87 µJ | gęste | 8,18/8,31 |
| hebb_par (etap 2) | 0,921/0,908 | 1,010/0,989 | 6,60 | gęste | 7,40/6,73 |
| hebb_reset | 0,919/0,911 | 0,921/0,916 | 6,60 | gęste | 7,20/7,53 |
| hebb_imp0 | 1,035/1,014 | 1,035/1,018 | 4,63 | 17% | 7,90/6,50 |
| hebb_imp | 1,031/1,006 | 1,031/1,009 | 4,59 | 6% | 7,41/6,71 |
| zlozona3 | 1,018/1,009 | 1,020/1,011 | 4,61 | 7% | 7,27/6,80 |
| delta_reset | 0,934/0,938 | 0,935/0,939 | 6,61 | gęste | 7,89/7,88 |

- F1 TAK (−0,14 względem transformera). F2 NIE: BPC +0,11 ponad hebb_reset (próg +0,05); aktywność 6% i energia 67% spełnione. F3 NIE (ziarno 0 lepsze o 0,013, ziarno 1 gorsze o 0,003, czyli remis). F4 NIE: żaden model nie kopiuje nowych imion. F5 NIE.
- Reset usuwa zależność od poprzednich bajek: BPC od zera = BPC strumieniowe. Delta z resetem: od zera 0,935 zamiast 1,98 (etap 2). Impulsy z resetem: 1,03 zamiast 1,49 (delta_imp).
- Wszystkie warianty z resetem biją transformer w BPC; impulsowe o 0,03–0,045 przy 67% energii.

## Etap 4 — impulsy także w uwadze + 200 MB (zapisane przed uruchomieniem)
Baza: `hebb_imp` (hebb + reset + impulsowe MLP, λ=0,1). Nowość: wejścia do projekcji q/k/v, wyjścia `o` i pierwszej warstwy MLP są kodowane impulsami całkowitymi s = clamp(round(u), −K, K) (gradient STE), potem skala α na kanał (wliczalna w wagi, więc mnożenia zastępuje dodawanie). Koszt: każdy impuls |s|=1 to jedno dodawanie (AC) na każde wyjście, impuls 2 to dwa itd. Gęste zostają: odczyt/zapis pamięci S, splot, głowa wyjściowa (liczone jako MAC). Brak dodatkowej kary na nowe impulsy.
Warianty 60M, 2 ziarna:
1. `imp_all1` — K=1 (impulsy −1/0/+1).
2. `imp_all3` — K=3 (impulsy seryjne do ±3).
200M (cały train.txt, 209M znaków, ten sam słownik), 2 ziarna: `transformer`, `hebb_reset` oraz lepszy z 1–2 wg BPC 60M (średnia ziaren).
Kryteria:
- G1: `imp_all1` BPC ≤ transformer (1,064/1,051) i energia ≤ 30% transformera (2,06 µJ), w obu ziarnach.
- G2: `imp_all3` BPC ≤ `hebb_imp` + 0,03 i energia ≤ 40% transformera, w obu ziarnach.
- G3: przy 200M przewaga `hebb_reset` nad transformerem (średnia ziaren) ≥ przewaga przy 60M (0,143).
- G4: wybrany wariant impulsowy przy 200M BPC ≤ transformer przy 200M w obu ziarnach.

### Wyniki etapu 4 (ziarno 0/1)
60M:
| wariant | BPC 60M | energia/znak | impulsy wejść na warstwę/znak (qkv, o, MLP) | imiona „blisko” |
|---|---|---|---|---|
| imp_all1 (K=1) | 1,157/1,157 | 1,11 µJ (16%) | 136/131/143 | 7,54/7,59 |
| imp_all3 (K=3) | 1,104/1,075 | 1,43 µJ (21%) | 202/208/230 | 7,32/6,06 |
200M (pierwsze 200M z 206,6M znaków train.txt, 48 828 kroków; wybrany imp_all3):
| wariant | BPC 60M w tym przebiegu | 100M | 200M | energia | imiona „blisko” |
|---|---|---|---|---|---|
| transformer | 1,090/1,075 | 1,011/0,995 | 0,929/0,911 | 6,87 µJ | 8,15/7,75 |
| hebb_reset | 0,943/0,926 | 0,869/0,853 | 0,795/0,783 | 6,60 µJ | 6,63/6,15 |
| imp_all3 | 1,106/1,089 | 1,024/1,012 | 0,950/0,939 | 1,59 µJ (23%) | 5,53/5,34 |
- G1 NIE (BPC +0,10 ponad transformer; energia 16% spełniona). G2 NIE (+0,07 ponad hebb_imp; energia 21% spełniona). G3 NIE: przewaga hebb_reset 0,131 przy 200M vs 0,143 przy 60M (stała, nie rośnie). G4 NIE: imp_all3 gorszy od transformera o 0,021/0,028.
- Opisowo: impulsy seryjne (K=3) wyraźnie lepsze od −1/0/+1. Liczba impulsów rośnie z treningiem (energia 1,43 → 1,59 µJ). Strata imp_all3 do transformera maleje z 0,032 (60M) do 0,025 (200M). Czasy przy 4 równoległych przebiegach: transformer 460 s, hebb_reset 690 s, imp_all3 750 s.

## Etap 5 — szersza sieć impulsowa (zapisane przed uruchomieniem)
Konfiguracja jak `imp_all3` (hebb + reset + impulsowe MLP λ=0,1 + impulsy seryjne K=3 na wejściach projekcji), 3 warstwy, 200M znaków (cały train.txt), 2 ziarna. Szerokość przez zmienne SZER/GLOWY (MLP = 4×szerokość).
1. `imp3_w256` — d=256, 4 głowy (dk=64), MLP 1024.
2. `imp3_w320` — d=320, 5 głów (dk=64), MLP 1280.
3. `transformer_w256` — kontrola uczciwości: transformer d=256, 4 głowy.
Kryteria (porównanie z przebiegami 200M z etapu 4: transformer d=192 0,929/0,911, 6,87 µJ):
- H1: `imp3_w256` BPC ≤ transformer d=192 w obu ziarnach i energia ≤ 50% (3,43 µJ).
- H2: `imp3_w320` BPC ≤ transformer d=192 − 0,03 w obu ziarnach i energia ≤ 70% (4,81 µJ).
- H3: `imp3_w256` BPC ≤ `transformer_w256` w obu ziarnach (ta sama szerokość).
Opisowo: wykres jakość vs energia dla wszystkich modeli 200M, liczba parametrów, pamięć imion.

### Wyniki etapu 5 (200M, ziarno 0/1)
| model | parametry | BPC 60M | 100M | 200M | energia/znak | imiona „blisko” |
|---|---|---|---|---|---|---|
| transformer d=192 (etap 4) | 1,38M | 1,090/1,075 | 1,011/0,995 | 0,929/0,911 | 6,87 µJ | 8,15/7,75 |
| transformer_w256 | 2,45M | 1,016/1,026 | 0,937/0,940 | 0,859/0,859 | 11,87 µJ | 6,43/6,48 |
| imp3_w256 | 2,43M | 1,040/1,022 | 0,962/0,953 | 0,888/0,878 | 2,67 µJ (39%) | 5,27/3,62 |
| imp3_w320 | 3,77M | 0,991/1,000 | 0,921/0,927 | 0,845/0,850 | 3,78 µJ (55%) | 3,85/4,15 |
| hebb_reset d=192 (etap 4) | 1,38M | 0,943/0,926 | 0,869/0,853 | 0,795/0,783 | 6,60 µJ | 6,63/6,15 |
- H1 TAK (w256 lepszy od transformera d=192 o 0,04/0,03 przy 39% energii). H2 TAK (w320 lepszy o 0,08/0,06 przy 55%). H3 NIE (w256 gorszy od transformera tej samej szerokości o 0,029/0,019).
- Opisowo: w320 jest lepszy od transformer_w256 (0,848 vs 0,859) przy 32% jego energii, ale ma 1,5× więcej parametrów. Impulsy na znak rosną z szerokością (~1,2 na kanał). Pamięć imion poprawia się z szerokością (3,6–5,3 bita/literę vs 6,4 transformer_w256), nadal daleko od kopiowania. Gęsty hebb_reset d=192 wciąż najlepszy jakościowo.

## Etap 6 — sieć impulsowa 448 i koszt impulsów przy tej samej szerokości (zapisane przed uruchomieniem)
200M znaków, 2 ziarna, 3 warstwy, dk=64, MLP = 4×d.
1. `imp3_w448` — konfiguracja imp_all3, d=448, 7 głów.
2. `hebb_reset_w448` — gęsta, d=448, 7 głów.
3. `hebb_reset_w320` — gęsta, d=320, 5 głów (para do imp3_w320 z etapu 5).
Kryteria:
- I1: `imp3_w448` BPC ≤ hebb_reset d=192 (0,795/0,783) w obu ziarnach i energia ≤ transformer d=192 (6,87 µJ).
- I2: koszt impulsów przy tej samej szerokości ≤ 0,05 BPC (imp3 − hebb_reset, średnia ziaren) przy d=320 i przy d=448.
Opisowo: krzywa jakość vs energia, parametry, pamięć imion, czas treningu.

## Etap 7: nauka na bieżąco bez zapominania (rejestracja przed wynikami, 30.12.2026)

Modele: hebb_reset i imp_all3, d=192, 200M (wyniki4_200), ziarna 0 i 1. Skrypt `etap7.py`.
Zadanie: 10 zmyślonych słów podstawionych za częste rzeczowniki (dog→wug, cat→dax, ball→blicket, tree→fep, bird→zavel,
park→kroop, box→mibble, car→yorn, hat→plonk, bear→drax). Strumień: 100 bajek nauki (10 na słowo, z niewidzianej końcówki train),
potem 1000 zwykłych bajek (zakłócenie). Test: 25 bajek walidacyjnych na słowo; miara = bity na całe słowo przy PIERWSZYM
wystąpieniu w bajce (pamięć szybka nie pomaga, reset). Zapominanie = BPC na całym val (1M znaków).
Metody: M0 brak nauki; M1 naiwne douczanie online; M2a sen (powtórka 25% najbardziej zaskakujących okien dnia ×2, pół na pół ze starymi
danymi); M2b sen bez starych danych; M3 pamięć długa (epizodyczna kNN, zapis przy zaskoczeniu > θ, bez gradientu);
M4 statystyki klas (LDA jak Life Engineering, bez gradientu).
Hiperparametry wybierane WYŁĄCZNIE na dev (3 inne słowa: toy→glorp, sun→snerf, flower→vimble, inne bajki), ziarno 0,
reguła: max zysk przy pogorszeniu tekstu dev ≤ 0,01 bita.
- J1: najlepsza z M2/M3/M4 po zakłóceniu obniża bity nowego słowa o ≥50% względem M0, przy pogorszeniu BPC val ≤ +0,01, dla obu typów sieci (średnia 2 ziaren).
- J2: ta metoda zachowuje ≥80% zysku z chwili po nauce do końca strumienia.
- J3: ta metoda dominuje M1 (zysk ≥ M1 i zapominanie ≤ M1).
Ograniczenia z góry: 1 kolejność strumienia na ziarno, słowa podstawione za istniejące rzeczowniki (uczenie „nowej nazwy znanej rzeczy”, nie nowego pojęcia).
Pomysł 1 w wersji dosłownej (druga macierz Hebba bez resetu) wymagałby nowego treningu; tu testowany jako pamięć epizodyczna.

### Etap 6: wyniki (200M, 2 ziarna)
| model | d | parametry | BPC | energia µJ/znak | imiona blisko |
|---|---|---|---|---|---|
| imp3_w448 | 448 | 7,34M | 0,815/0,811 | 6,34 | 4,44/3,22 |
| hebb_reset | 320 | 3,77M | 0,698/0,694 | 18,0 | 3,29/4,32 |
| hebb_reset | 448 | 7,34M | 0,667/0,661 | 34,7 | 3,28/3,10 |
- I1: NIE. 0,813 > 0,789 (hebb_reset d192), energia 6,34 ≤ 6,87 spełniona.
- I2: NIE. Koszt impulsów 0,152 (d320) i 0,150 (d448), daleko ponad 0,05; nie maleje z szerokością.
- Wniosek: przy ~6,5 µJ gęsta hebb_reset d192 (0,789) wygrywa z impulsową d448 (0,813). Impulsy mają sens tylko w reżimie < ~6 µJ.

### Etap 7: wyniki (2 ziarna; spadek bitów nowego słowa po 1000 bajkach zakłócenia; zmiana BPC val)
| metoda | gęsta hebb_reset | impulsowa imp_all3 |
|---|---|---|
| M1 naiwne (lr 3e-5) | 34/31%, +0,005 | 16/17%, +0,003 |
| M2a sen ze starymi | 30/22%, +0,006 | 13/11%, +0,006 |
| M2b sen bez starych | 35/28%, +0,015 | 17/15%, +0,011 |
| M3 pamięć długa (θ=0, λ 0,15/0,3) | 48/50%, −0,001 | 51/48%, −0,013 |
| M4 statystyki LDA | −13/−29%, +0,36/+0,86 (niestabilne) | 1/1%, +0,05/+0,01 |
Znane słowo (prawdziwy rzeczownik): 4,3 bita; nowe bez nauki: 30–34 bity.
- J1: NIE, o włos (M3 49,0% i 49,5% < 50%; zapominanie spełnione, nawet poprawa).
- J2: TAK (M3 retencja 0,85/0,86 i 0,81/0,80).
- J3: TAK (M3 dominuje M1 w obu sieciach).
- Koszt M3: zapis wszystkiego, 886 tys. wpisów, 341 MB, przeszukanie 170 mln MAC na znak (~100× sieć). Wersja oszczędna (zapis tylko zaskoczeń, θ=2) psuła zwykły tekst na dev.
- Sen nie pobił naiwnego douczania; stare dane zmniejszyły zapominanie (0,006 wobec 0,015), ale też zysk.
- Impulsowa uczy się gradientem 2× słabiej (16% wobec 32%); z pamięcią długą tak samo dobrze jak gęsta.

## Etap 8: pamięć długa poprawiona (rejestracja przed wynikami, 30.12.2026)
Te same dane, modele i miary co etap 7 (`etap8.py`). Temperatura kNN z wyboru dev etapu 7 (16 gęsta, 4 impulsowa).
- M5 pamięć z bramką: zapis wszystkiego, waga pamięci λ = σ(w·[1, niepewność sieci, log odległości do najbliższego wpisu, pewność pamięci]);
  4 liczby dopasowane na dev (per ziarno), cel: średnia NLL tekstu dev + średnia NLL znaków nowych słów dev.
- M6 pamięć oszczędna: limit C wpisów (dev: 20k/50k, ziarno 0), zapominanie najmniej wartych (wartość = zaskoczenie przy zapisie + 1 za każde trafne podpowiedzenie),
  szukanie przybliżone (256 grup, przeszukiwane 8 najbliższych), bramka jak M5 (dopasowana ponownie).
- M7 pamięć + sen: M6 + co 100 bajek powtórka 25% najbardziej zaskakujących okien ×2 pół na pół ze starymi danymi (lr z dev: 3e-5/1e-4),
  potem usunięcie wpisów dnia, które sieć zna już sama (< 1 bit), i odświeżenie pozostałych.
- K1: M5 obniża bity nowego słowa o ≥50% (obie sieci, średnia ziaren), zmiana BPC val ≤ +0,01.
- K2: M6 zachowuje ≥90% zysku M5 przy pamięci ≤ 1/10 M3 (≤ 34 MB) i dodatkowej energii ≤ energii samej sieci.
- K3: M7 zysk ≥ M6 + 5 pkt proc., zmiana BPC ≤ +0,01; dodatkowo raport, ile wiedzy zostaje w samych wagach (pamięć wyłączona).
- Poprawka po pierwszym przebiegu dev (przed testem): bramka dopasowana z równą wagą słów i tekstu psuła tekst dev o +0,09–0,15 BPC.
  Teraz waga słów α wybierana malejąco (1…0), pierwsza z pogorszeniem tekstu dev ≤ 0,008 bita. M7 ma własną bramkę dopasowaną po śnie
  (usuwanie znanych wpisów zmienia skład pamięci; bez tego +1,0 BPC na dev). Kryteria K1–K3 bez zmian.

### Etap 8: wyniki (test, 2 ziarna; wybór dev: C=50k, lr 3e-5)
| metoda | gęsta: spadek bitów / retencja / ΔBPC | impulsowa: spadek / retencja / ΔBPC | pamięć | energia pamięci µJ/znak |
|---|---|---|---|---|
| M3 (etap 7) | 49% / 0,85 / −0,001 | 50% / 0,80 / −0,013 | 341 MB | 783 |
| M5 bramka | 51,8% / 0,82 / +0,001 | 48,4% / 0,80 / −0,016 | 341 MB | 783 |
| M6 oszczędna | 51,9% / 0,93 / +0,004 | 45,8% / 0,92 / +0,002 | 20,3 MB | 2,1 |
| M7 + sen | 47,9% / 0,84 / +0,012 | 38,7% / 0,88 / +0,007 | 16–17 MB | 2,2–2,3 |
M7: w samych wagach zostaje 17–25% (gęsta) i 10–11% (impulsowa) zysku; usunięto 156–189 tys. wpisów.
- K1: gęsta TAK (51,8%), impulsowa NIE (48,4%).
- K2: gęsta TAK (100% zysku M5, 20 MB, 2,1 µJ < 6,6 µJ); impulsowa: zysk 95% ✓, pamięć ✓, energia 2,1 > 1,6 µJ sieci ✗.
- K3: NIE (sen obniża zysk i psuje tekst o 0,01–0,014 w gęstej).

## Etap 9: nauka nowych faktów i pytania o nie (rejestracja przed wynikami, 30.12.2026)
`etap9.py`. 24 zmyślone postacie (imiona sprawdzone: brak w danych), każda z 3 losowymi faktami: jedzenie, kolor, miejsce
(po 8 możliwości, każda wartość u 3 postaci, więc zgadywanie „ulubionej odpowiedzi” daje 12,5%). Fakty podane 1× (8 postaci), 3× (8), 10× (8)
w bajkach z wstępem „Once upon a time, there was a little girl named X. X loved to eat carrots. …” + zwykła bajka.
Strumień: 200 bajek (112 z faktami, wymieszane) + 1000 zwykłych. Pytanie w nowej bajce, bez faktów w kontekście, wybór 1 z 8
(miara główna: skalibrowana = log p(odp | X) − średnia log p(odp | 4 nieznane imiona)). Dwa sformułowania: dosłowne (jak w nauce)
i inne („X ate some …”, „X liked the color …”, „X went home to the …”). Odniesienie: fakty w tej samej bajce (pamięć szybka).
Modele: hebb_reset d192, imp_all3 d192, hebb_reset d320 (wyniki6), po 2 ziarna. Metody: M0, M1 naiwne (lr 3e-5), M6 pamięć oszczędna (C=50k, bramka z dev etapu 7/8).
- L1: M6, hebb_reset d192, dosłowne, fakty 3×: skalibrowana trafność na końcu ≥ 50%, ΔBPC ≤ +0,01.
- L2: M6 ≥ M1 + 15 pkt proc. dla 3× i 10× (hebb_reset d192, dosłowne).
- L3: najlepsza metoda, inne sformułowanie, 10×: ≥ 25% (2× zgadywanie).
- L4 (opisowe): d320 vs d192 i impulsowa vs gęsta.
Ograniczenia z góry: 24 pytania na grupę ekspozycji na ziarno (błąd ±~7 pkt proc.); fakty to proste skojarzenia imię→słowo.

### Etap 9 — wyniki (2 ziarna, 24 pytania/komórka/ziarno, szansa 12.5%, trafność skalibrowana %)

| sieć | metoda | dosł 1× | 3× | 10× | inne 1× | 3× | 10× | ΔBPC |
|---|---|---|---|---|---|---|---|---|
| hebb_reset d192 | M0 | 21 | 15 | 6 | 12 | 15 | 15 | — |
| | w kontekście | 23 | 42 | 31 | 38 | 31 | 33 | — |
| | M1 koniec | 19 | 21 | 12 | 17 | 15 | 12 | +0.005 |
| | M6 koniec | 19 | 19 | 15 | 19 | 15 | 17 | +0.005 |
| imp_all3 d192 | M0 | 15 | 12 | 17 | 15 | 12 | 12 | — |
| | w kontekście | 12 | 40 | 27 | 27 | 35 | 35 | — |
| | M1 koniec | 12 | 10 | 15 | 19 | 12 | 8 | +0.003 |
| | M6 koniec | 15 | 12 | 21 | 15 | 15 | 19 | +0.003 |
| hebb_reset d320 | M0 | 17 | 10 | 12 | 15 | 8 | 12 | — |
| | w kontekście | 46 | 60 | 52 | 54 | 67 | 60 | — |
| | M1 koniec | 17 | 15 | 25 | 17 | 8 | 12 | +0.004 |
| | M6 koniec | 19 | 17 | 4 | 10 | 10 | 12 | +0.008 |

- L1 NIE (M6 gęsta d192 dosł. 3× = 19% ≪ 50%).
- L2 NIE (M6 nie ≥ M1 + 15 pp).
- L3 NIE (najlepsze "inne sformułowanie" 10× ≈ 19–21% < 25%).
- L4: trwała nauka faktów nie działa w żadnej metodzie ani szerokości (wszystko ≈ szansa ±7 pp). Fakty trzyma tylko szybka pamięć w kontekście: d192 ≈ 30–40%, d320 ≈ 55–60%.
- Wniosek: etapy 7–8 nauczyły *formy słowa*, nie *wiązania* imię→cecha. Klucz kNN w miejscu cechy słabo koduje imię sprzed 20–40 znaków. Kandydaci dalej: klucz pamięci warunkowany stanem Hebba / bytem, konsolidacja macierzy S z historii do pamięci długiej, większa szerokość.

## Etap 10 — pamięć epizodów (migawki macierzy Hebba S) i sen intensywny (zapisane PRZED testem)

Pomysł: fakt w kontekście działa (d192 ≈ 33%, d320 ≈ 57%), więc zamiast pamiętać znaki (kNN) pamiętamy całe *stany* szybkiej pamięci.
- **M8 epizody**: przy czytaniu strumienia co 128 znaków zapisujemy migawkę S (wszystkie warstwy, fp16) z id bajki i zaskoczeniem.
  Klucz = losowa projekcja S do 512 wymiarów na warstwę, wycentrowana średnią magazynu, znormalizowana.
  Przywołanie "przy wskazówce": po przeczytaniu prefiksu (pytanie / pierwsze 64 znaki bajki) liczymy klucz z bieżącego S,
  bierzemy top-k migawek (softmax cos/τ, τ=0.05), jeśli najlepsze cos ≥ θ: R = β·Σ w·S_i wstawiamy jako pamięć "sprzed bajki"
  i czytamy bajkę jeszcze raz (2. przebieg). Bez gradientu.
- **M8s**: to samo, ale zapisujemy tylko migawki o zaskoczeniu powyżej 75. percentyla (próg z dev).
- **M9 sen intensywny** (kontrola, czy wagi w ogóle zmieszczą fakty): po każdym dniu (100 bajek) powtórka 25% najbardziej zaskakujących okien ×5, 50/50 ze starymi danymi; lr 3e-4 i 1e-3 (obie raportowane, bez wyboru).
- Strojenie (ziarno 0, osobny dev: 12 innych postaci, 300 bajek zakłócających, 200 bajek walidacji): wariant klucza {wszystkie warstwy, w0, w1, w2} × k {1,3} × β {0.5,1,2,4}
  wg średniej trafności skalibrowanej na dev; potem θ rosnąco z {−1, 0, .1, .2, .3, .4, .5, .6, .8, 1.01} — pierwsze, przy którym ΔBPC tekstu dev po wskazówce ≤ 0.008.
- Sieci: hebb_reset d192, imp_all3 d192, hebb_reset d320; 2 ziarna; te same postacie i strumień co etap 9.

Kryteria:
- **N1**: M8 na hebb_reset d320, średnia z 6 komórek (koniec) ≥ 30% (szansa 12.5%, M6 = 12%).
- **N2**: M8 na hebb_reset d192 średnio ≥ 25%, i na d320 pytania innymi słowami (średnio 1/3/10×) ≥ 25%.
- **N3**: koszt tekstu: ΔBPC walidacji (300 bajek, znaki po wskazówce) ≤ +0.01.
- **N4**: M9: któreś ustawienie średnio ≥ 25% przy ΔBPC walidacji ≤ +0.02.
- Diagnostyka: trafność przywołania (czy top-1 migawka pochodzi z bajki tej postaci), pamięć w bajtach, MAC na wskazówkę.
- **Poprawka w fazie dev (przed testem):** pierwszy przebieg pokazał, że cos klucza do migawek wynosi ≈0.99 dla wszystkiego, więc próg θ na cos był bezużyteczny
  (θ ≤ 0.8 → +0.045 BPC na tekście dev, θ = 1.01 → pamięć wyłączona). Zmiana: (a) do siatki dodane wybielanie kluczy (PCA na warstwę, ε = 1% średniej wartości własnej),
  (b) bramka na z-score najlepszego dopasowania względem wszystkich migawek, θ_z z {−∞, 2, 3, 4, 5, 6, 8, 10, 15, +∞}. Reguła wyboru bez zmian.
  Uwaga: przerwany przebieg doszedł do testu z wyłączoną pamięcią (wynik = M0); widziałem tylko trafność przywołania top-1 (10×: 62–75%), nie użyłem jej do strojenia.
- **Druga poprawka dev (przed testem):** z-score też nie oddziela pytań od zwykłego tekstu (pamięć zawsze włączona: +0.06 BPC dev; θ_z=15: pamięć prawie nieużywana).
  Zamiast progu: dwa przebiegi (bez pamięci / z pamięcią) mieszane per znak, λ = σ(g·[1, H_bez, H_z, z/10]); g dopasowane na dev jak w etapie 8
  (waga faktów α malejąco z {1,.3,.1,.03,.01,.003,0}, pierwsze α z ΔBPC tekstu dev ≤ 0.008). Konfiguracja klucza wybierana jak wcześniej (czyste przywołanie).

### Etap 10 — wyniki (2 ziarna; średnia trafność skalibrowana z 6 komórek po 1000 bajkach, szansa 12.5%)

| sieć | M0 | kNN M6 (et.9) | M8 epizody | M8 bez bramki | M8s rzadkie | M9 sen 3e-4 | w kontekście |
|---|---|---|---|---|---|---|---|
| hebb_reset d192 | 13.5 | 17.0 | 21.2 | 29.5 | 24.3 | 19.1 (ΔBPC +0.39) | 33.0 |
| imp_all3 d192 | 14.6 | 16.0 | 21.5 | 22.6 | 25.7 | 8.0 (+0.20) | 29.5 |
| hebb_reset d320 | 12.5 | 12.2 | 27.1 (z0 36.1, z1 18.1) | 33.3 | 29.5 | 20.5 (+0.48) | 56.6 |

- Koszt tekstu M8 z bramką: +0.002…+0.006 BPC (impulsowa −0.002); M8s: +0.001…+0.010. Bez bramki ≈ +0.06.
- Przywołanie top-1 (właściwa bajka): pytania innymi słowami 3×/10× 46–100%, dosłowne 1× tylko 8–38% (szablon zdania myli postacie).
- Pamięć: M8 472 MB (d192) / 1018 MB (d320), M8s 100 / 221 MB; 27–44 M MAC na wskazówkę (+ drugi przebieg bajki).
- **N1 NIE** (d320 27.1% < 30%; duży rozrzut ziaren 36 vs 18 — konfiguracja z dev ziarna 0 słabo przenosi się na ziarno 1).
- **N2 częściowo**: d192 21.2% < 25% NIE; d320 inne słowa średnio 27% ≥ 25% TAK.
- **N3 TAK** (≤ +0.01). **N4 NIE** (sen w wagach: max 20.5% i niszczy tekst o +0.2…+0.9 BPC).
- Wniosek: pierwszy mechanizm, który trwale trzyma fakty powyżej szansy (≈2× szansa) przy niemal zerowym koszcie tekstu, ale daleko do pamięci w kontekście.
  Wąskie gardło: (1) bramka obcina ~1/4 zysku, (2) przywołanie przy dosłownym pytaniu, (3) strojenie per ziarno. Rzadka pamięć (25% migawek) jest nie gorsza i 4.5× mniejsza.

## Porównanie z mini-llm-cpu (zoptymalizowany transformer BPE) — 2026-12-30

Te same dane (pierwsze 200M znaków TinyStoriesV2 train), ta sama walidacja (1M znaków valid), metryka bity/znak.
Ich model: GPT z RMSNorm, RoPE, QK-norm, bramka uwagi, ReLU², Muon+AdamW, WSD, BPE 4096 (3.92 znaku/token), T=256 tokenów.
Energia liczona tym samym modelem 45 nm (MAC 4.6 pJ), na znak, ctx 128 tokenów. Czas: 3–4 przebiegi naraz na 5090.

| Model | Parametry | Znaki treningu | BPC | Energia/znak | Czas |
|---|---|---|---|---|---|
| mini mod d96 L4 | 0.84M | 200M | 0.674 | 1.10 µJ | 205 s |
| mini mod d128 L4 | 1.31M | 200M | 0.625 | 1.69 µJ | 200 s |
| mini mod d192 L6 | 3.44M | 200M | 0.558 | 4.39 µJ | 305 s |
| mini mod d256 L6 | 5.77M | 20M / 50M / 200M | 0.703 / 0.614 / 0.531 | 7.24 µJ | 31 / 76 / 300 s |
| mini mod d384 L8 | 15.7M | 200M | 0.494 | 19.4 µJ | 400 s |
| mini gpt2 d256 L6 (bez sztuczek, BPE) | 5.85M | 200M | 0.572 | 7.23 µJ | 83 s |
| mini repo checkpoint 5 min CPU | 5.77M | ~18M | 0.788 | 7.24 µJ | 5 min CPU |
| nasz hebb_reset d192 | 1.38M | 200M | 0.789 | 6.60 µJ | 690 s |
| nasz hebb_reset d448 | 7.34M | 200M | 0.664 | 34.7 µJ | 1982 s |
| nasz imp_all3 d192 (impulsowy) | 1.38M | 200M | 0.945 | 1.59 µJ | 750 s |
| nasz transformer znakowy d192 | 1.40M | 200M | 0.920 | 6.87 µJ | 460 s |

Werdykt: zoptymalizowany transformer wygrywa na każdej osi.
- Przy tej samej energii (~1.6 µJ): 0.625 vs 0.945 BPC (nasza impulsowa).
- Przy tej samej jakości (~0.665): 1.1 µJ vs 34.7 µJ (~30× mniej) i ~10× krótszy trening.
- Główne źródło przewagi: tokenizacja BPE (zwykły GPT-2 z BPE już 0.572 vs nasz transformer znakowy 0.920), potem Muon i nowoczesne bloki (0.572 → 0.531).
Wniosek: porównania znak-vs-znak były uczciwe między sobą, ale nie z najlepszym transformerem. Następny krok: BPE + Muon dla hebb_reset/imp_all3.
Skrypt: bpe_porownanie.py, wyniki: wyniki_bpe/.

## Etap 11 — nasze sieci z tokenizerem BPE, Muonem i sztuczkami mini-llm-cpu (prerejestracja, 2026-12-30)

Dane: te same tokeny BPE 4096 co w porównaniu (200M znaków), strumienie B=32, okna L=128 tokenów, reset na tokenie eot (=0). d192, 3 warstwy, ziarno 0 (potem ziarno 1 dla najlepszych).
Warianty (hebb_reset = hr, imp_all3 = imp):
- A `*_adam`: tylko tokenizer (nasz przepis: Adam 1e-3, cosinus).
- B `*_muon`: + Muon (macierze bloków) + AdamW (0.8, 0.95) + WSD.
- C `*_mod`: + RMSNorm, zero-init wyjść, x0-skip, bramka sigmoid na głowę, wspólne embedding/głowa + softcap 15; hr dodatkowo ReLU² w MLP (imp zostaje z impulsami).
Energia na znak = nasz model energii na token / 3.92 znaku na token.
Kryteria:
- P1: sam tokenizer poprawia hr d192 o ≥ 0.10 BPC (0.789 → ≤ 0.689).
- P2: Muon+WSD dokłada ≥ 0.02. P3: sztuczki C dokładają ≥ 0.02.
- P4 (główne): najlepszy hr leży poniżej linii transformera mini (interpolacja liniowa BPC po log energii między mod_d128 1.69 µJ/0.625 a mod_d192 4.39 µJ/0.558).
- P5: najlepszy imp ma BPC ≤ transformer o tej samej lub mniejszej energii (mod_d96: 1.10 µJ, 0.674).
Porzucenie: jeśli P4 i P5 oba NIE, to sama architektura nie wnosi przewagi w jakości na energię.

### Etap 11 — wyniki (2 ziarna, 200M znaków, d192, 6 przebiegów naraz na 5090)

| Wariant | BPC s0 / s1 | Energia/znak | Czas (6 naraz) |
|---|---|---|---|
| hr znakowy (etap 6, odniesienie) | 0.795 / 0.783 | 6.60 µJ | 690 s (4 naraz) |
| hr_adam (sam BPE) | 0.647 / 0.646 | 2.59 µJ | 290–300 s |
| hr_muon | **0.602 / 0.602** | 2.59 µJ | 343–400 s |
| hr_muon + sztuczki C | 0.607 / 0.612 | 2.59 µJ | 344–449 s |
| imp znakowy (odniesienie) | 0.950 / 0.939 | 1.59 µJ | 750 s |
| imp_adam | 0.726 / 0.725 | 1.26 µJ | 318–336 s |
| imp_muon | **0.676 / 0.678** | 1.31 µJ | 346–436 s |
| imp_muon + sztuczki C | 0.699 / 0.698 | 1.21 µJ | 324–480 s |
Sam (w teście dymnym) krok trwa ~4–6 ms → pełny trening ~50–80 s w pojedynkę.

Werdykty:
- P1 TAK (0.789 → 0.646, −0.14). P2 TAK (−0.045 hr, −0.05 imp). P3 NIE (sztuczki C pogarszają: +0.007 hr, +0.021 imp).
- P4 NIE o włos: hr_muon 0.602 przy 2.59 µJ, linia transformera w tym punkcie 0.595 (różnica 0.007, transformer 1 ziarno).
- P5 NIE o włos: imp_muon 0.677 przy 1.31 µJ vs mod_d96 0.674 przy 1.10 µJ (linia przy 1.31 µJ ≈ 0.654).
- Warunek porzucenia formalnie spełniony: architektura nie daje przewagi jakość/energia, ale przepaść ~30× zniknęła — jesteśmy praktycznie na linii transformera.
- Uwaga: w imp głowa d×V (786k MAC) to ~70% energii; to główny cel dalszych oszczędności.

## Etap 12 — długi tekst: książki PG-19 (prerejestracja, 2026-12-30)

Pytanie: czy na długich tekstach nasza sieć (stała pamięć i stały koszt na token) ma przewagę jakość/energia nad transformerem mini-llm-cpu.
Dane: PG-19 (emozilla/pg19). Train = pierwsze 200M znaków książek z train/0 (całe książki po kolei). Kontrola = 50 książek validation, każda obcięta do 200k znaków.
Tokenizer: nowy BPE 4096 wytrenowany na książkach, ten sam dla wszystkich; token 0 = granica książki.
Sieci (1 ziarno): nasze hr_muon d192, imp_muon d192, hr_muon d320 (przepis z etapu 11; okno uczenia 128 tokenów, stan płynie przez całą książkę).
Transformer mini modern d128 L4 i d192 L6, każdy z kontekstem T = 256 / 1024 / 2048 (B·T = 8192 tokenów na krok), ta sama liczba tokenów.
Ocena per książka od jej początku: transformer okna T z przesuwem T/2; nasza sieć czyta całą książkę strumieniem.
Energia: nasza stała; transformer liczony przy kontekście = T (stan ustalony z pamięcią KV).
Kryteria:
- D1 (główne): hr_muon d192 albo d320 leży poniżej granicy transformera (najlepsze BPC przy tej samej energii, interpolacja po log energii po WSZYSTKICH wariantach T).
- D2: na tokenach „dalekiego powrotu” (rzadki token, para tokenów widziana w książce, ale nie w ostatnich 2048 tokenach) nasza sieć ma mniej bitów niż transformer T=2048 o podobnej lub większej energii.
- D3: zysk naszej sieci z pozycji (bity na tokenach ≥4096 względem 256–1024) jest większy niż transformera T=256.
Porzucenie: D1 i D2 oba NIE → na długim tekście przewagi nie ma.

### Etap 12 — wyniki (książki PG-19, 200M znaków, BPE 4096 z książek, 3.24 znaku/token na kontroli)

| Model | Energia/znak | BPC (ziarna) | Bity/token na „dalekich” tokenach |
|---|---|---|---|
| tf d96 T256 | 1.47 µJ | 1.723 | 6.588 |
| imp_d192 (nasza) | 1.59 µJ | 1.724 | 6.632 |
| tf d128 T256 | 2.24 µJ | 1.668 / 1.671 | 6.384 / 6.392 |
| tf d96 T1024 | 2.31 µJ | 1.732 | 6.640 |
| **hr_d192 (nasza)** | **3.13 µJ** | **1.638 / 1.640** | **6.316 / 6.318** |
| tf d128 T1024 | 3.36 µJ | 1.650 / 1.658 | 6.417 / 6.422 |
| tf d128 T2048 | 4.85 µJ | 1.673 | 6.461 |
| tf d192 T256 | 5.73 µJ | 1.546 | 6.030 |
| hr_d320 (nasza) | 7.45 µJ | 1.572 | 6.061 |
| tf d192 T1024 | 8.25 µJ | 1.525 | 6.049 |
| tf d192 T2048 | 11.60 µJ | 1.525 | 6.097 |

Werdykty:
- D1 TAK dla d192: hr_d192 1.639 (2 ziarna) vs granica transformera w tym punkcie ≈ 1.657; lepszy od tf d128 T1024 przy mniejszej energii (rozrzut ziaren ~0.002–0.008). NIE dla d320: tf d192 T256 daje 1.546 przy 5.73 µJ, nasza d320 1.572 przy 7.45 µJ.
- D2 TAK: hr_d192 6.32 bita vs tf d128 T2048 6.46 (większa energia). Ale transformery T256 nie są gorsze od T2048 na tych tokenach → metryka mierzy głównie ogólną jakość, nie pamięć sprzed 2048 tokenów.
- D3 TAK słabo: zysk z pozycji 256–1k → 16k+ 0.07 vs 0.05 (tf T256); zaburzone treścią (początki książek są inne).
- imp_d192: remis z tf d96 T256 (1.724 vs 1.723), transformer o 8% tańszy.
- Wniosek: na długim tekście jest mała, potwierdzona przewaga w małym rozmiarze (~0.02 BPC, ~10% mniej energii), znika przy d320. Dłuższy kontekst prawie nie pomaga małym transformerom, a kosztuje; nasza stała pamięć wykorzystuje go za darmo, ale też zyskuje z niego niewiele.

## Etap 13 — „strumień wiedzy” (prerejestracja, 2026-12-30)

Pytanie: kto zapamiętuje fakty widziane RAZ, po długim czasie, bez psucia języka, i potrafi je łączyć.
Świat: wymyślone imiona; każda osoba ma zwierzę (20), kolor (10), jedzenie (15), zabawkę (12) i przyjaciela.
Fakty jako zdania „ Note: Bilo has a pet frog.” / „ Note: Bilo's friend is Teva.”, pytania „ Q: What pet does Bilo have? A:” oraz dwuskokowe „ Q: What pet does Bilo's friend have? A:”.
Odpowiedź = najbardziej prawdopodobny token z listy danego typu (przypadek: 5–10%).
Trening wstępny (wszystkie modele te same dane): dokumenty z 3–8 bajek TinyStories z wplecionymi faktami o świeżych osobach i pytaniami 0–~800 tokenów później (uczy korzystania z kontekstu), tokenizer BPE 4096 z TinyStories.
Test: świat 1000 osób (5000 faktów), każdy fakt raz, przeplatany 2–4 zdaniami bajek z walidacji (~300k tokenów). Pytania w punktach kontrolnych co 4096 tokenów, warstwy opóźnienia: 0–256, 256–1k, 1k–4k, 4k–16k, 16k–64k, 64k+ tokenów.
Świat dev (ziarno 1) służy tylko do strojenia douczania; wyniki raportowane na świecie testowym (ziarno 2).
Rywale (etap 13a):
- R1 transformer d192 L6 z oknem 1024 (sam kontekst).
- R2 R1 douczany na bieżąco: po każdym fakcie k kroków AdamW na tym zdaniu (lr i k strojone na dev).
- R3 R1 + idealne wyszukiwanie (RAG): do pytania doklejane do 6 ostatnich faktów zawierających imię z pytania.
- Nasza sieć hr d192 / d320 w obecnej postaci (sama pamięć stanu), jako punkt odniesienia.
Jakość języka: BPC na zwykłych bajkach przed i po strumieniu (ważne dla R2).
Oczekiwania (nie progi): R1 ≈ przypadek powyżej 1k; R2 słabe i zapominające; R3 ≈ 100% na jednoskokowych, słabe na dwuskokowych poza oknem.
Kryteria dla naszej nowej pamięci (etap 13b, ustalone teraz):
- S1: dokładność jednoskokowa przy opóźnieniu ≥ 4k co najmniej o 20 pkt wyższa niż R2, przy pogorszeniu BPC zwykłych bajek ≤ 0.02.
- S2: dwuskokowe przy opóźnieniu ≥ 4k co najmniej o 15 pkt lepsze niż R3.
Porzucenie: S1 i S2 oba NIE.

### Etap 13 — stan po pierwszych pomiarach (zanim powstał wariant 13b)
- Dane: prep z zachowaniem oryginalnego formatowania bajek (pierwsza wersja gubiła nowe linie → BPC sztucznie gorsze; powtórzone).
- Odkrycie: po 1 epoce (64M tokenów) ani tf192, ani hr192 nie wiążą imienia z faktem (2 fakty tego samego typu → ~50%).
  tf192x3 (3 epoki) przechodzi „skok fazowy”: 1 skok w kontekście 96–100% przy 8 dystraktorach. hr192x3 nadal ~50% przy 2 faktach.
  ⇒ czytelnikiem (R1/R2/R3) jest tf192x3; nasza hr nie nadaje się na bazę pamięci, bo nie wiąże kluczy wielotokenowych.
- Odchylenie od planu: siatka R2 {1e-4,3e-4,1e-3}×{1,3} niszczyła model (BPC 0,60 → 1,3–4), więc dodano Adam 1e-6/1e-5/3e-5 i SGD {0,01; 0,1; 1}. R2 = najlepszy na dev wg 1 skoku ≥4k (przy BPC ≤ +0,02, a jeśli żaden tego nie spełnia, to najlepszy bez względu na BPC).

### Etap 13b — rejestracja (przed uruchomieniem)
Wariant „neurogeneza KV”: każdy przeczytany token zostaje w każdej warstwie i głowie nowym „neuronem pamięci” (klucz po QK-norm, przed RoPE, oraz wartość).
Zapis następuje od razu, bez gradientu i bez zmiany wag bazy tf192x3. Przy pytaniu ostatnie 24 pozycje każdej głowy biorą top-k neuronów z całej pamięci starszej niż okno 1024 i łączą je w jednym softmaksie z lokalną uwagą.
Neurony mają pozycję 0, a okno lokalne zaczyna się od pozycji P, więc pamięć wygląda na „P tokenów temu”.
- Strojenie tylko na świecie dev: k∈{8,32}, P∈{64,512}, warstwy∈{wszystkie, ≥2}.
- Kryteria (jak wcześniej):
  - S1: 1 skok ≥4k ≥ R2 + 20 pkt, a bity na znak ostatnich 24 pozycji okien bajek z pamięcią testową nie gorsze niż bez niej o więcej niż 0,02;
  - S2: 2 skoki ≥4k ≥ R3 + 15 pkt.
- Uczciwie: to bliskie znanym pracom (Memorizing Transformers 2022, Unlimiformer 2023), a nowe byłoby tylko „bez treningu + 2 skoki”. Jeśli S1 TAK, a S2 NIE, wynik nie jest przełomem, tylko potwierdzeniem znanej techniki.
- Wybór na dev, zanim zobaczyłem test (13b):
  - siatka pamięci rozszerzona o β (przesunięcie logitów pamięci) ∈ {0, −0,25, −0,5, −1, −1,5, −2, −4} i k ∈ {1, 2, 4, 32};
  - reguła „max 1 skok ≥4k przy ΔBPC ≤ 0,02” wybiera **k=1, od warstwy 0, P=512, β=0** (dev: 56,4%, ΔBPC +0,001, ale 1 skok <256 spada z 99 do 76%);
  - wariant pomocniczy „zrównoważony” to k=1, β=−1 (dev: 40,8%, lokalnie 98,8%);
  - R2 jest na dev na poziomie losowym we wszystkich 18 ustawieniach (6–9,5%) i zawsze psuje BPC o +0,23 lub więcej; wybór regułą „najlepszy bez względu na BPC”.

### Etap 13 — sprawdzenie odporności (2 światy testowe: test seed 2 + test2 seed 3, 95% Wilson)
| metoda | 1s<256 | 1s 256–1k | 1s 1k–4k | 1s ≥4k | 2s ≥4k | ΔBPC |
|---|---|---|---|---|---|---|
| hr192 (nasza Hebb) | 59.8 | 11.5 | 7.7 | 7.6 [6.5–8.9] | 8.3 | 0 |
| hr320 (nasza Hebb) | 58.8 | 17.9 | 7.3 | 7.6 [6.5–8.9] | 8.1 | 0 |
| tf192x3 okno 1024 (R1) | 99.6 | 85.1 | 7.2 | 7.2 [6.2–8.5] | 8.2 | 0 |
| R2 douczanie Adam 1e-6 k1 | 99.4 | 85.0 | 7.5 | 7.0 [5.9–8.3] | 8.8 | +0.018 |
| R2 douczanie Adam 3e-5 k3 (reguła) | 66.2 | 43.6 | 7.9 | 8.7 [7.5–10.0] | 9.4 | +0.52/+0.56 |
| tf192x3 + KV β0 | 72.2 | 38.4 | 59.7 | 56.1 [53.9–58.4] | 8.6 | +0.001 |
| tf192x3 + KV β−1 | 99.2 | 78.4 | 42.1 | 38.2 [36.0–40.4] | 8.6 | −0.001 |
| R3 RAG wyrocznia | 100 | 99.9 | 98.1 | 97.2 | 8.6 | 0 |
| tf192t4k (okno 4096, 3 ep.) | 8.0 | 7.6 | 7.5 | 8.3 | 9.1 | — NIEWAŻNY: nie przeszedł „przejścia fazowego” wiązania imion (poziom losowy nawet lokalnie), BPC 0.630 vs 0.604 |
Werdykt: S1 TAK (KV β0 56.1 vs R2 8.7, +47 pp, ΔBPC ≤0.002; β−1 +29 pp bez straty lokalnej). S2 NIE (2-hop ≈ losowo u wszystkich).
Uwaga: przewaga należy do transformera + pamięci KV (znana idea: Memorizing Transformers / Unlimiformer), nie do sieci Hebba. Jedno ziarno modelu. Brak ważnego rywala z dłuższym oknem.
