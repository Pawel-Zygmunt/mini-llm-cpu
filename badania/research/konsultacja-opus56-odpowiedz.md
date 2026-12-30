# Rekomendacja

Nie zaczynaj od reguły wzrostu. Postaw węższe pytanie: **kiedy zapis epizodu zamienia się w umiejętność i czy nowa struktura w tym pomaga?** Łączy ono B z Twoim najciekawszym wynikiem, czyli tym, że pamięć działa, ale nie jest umiejętnością.

Prace cytuję z pamięci, a literatury z 2026 r. mogę nie znać. Nowość sprawdź przed startem.

## 1. Ocena kierunków

**A. Meta-uczona reguła plastyczności i wzrostu: duże ryzyko, nie na start.**
- Pole jest zajęte: Miconi i in. 2018 (różniczkowalna plastyczność), Najarro i Risi 2020 (reguły Hebba szukane ewolucją), Kirsch i Schmidhuber 2021 (VSML), Najarro, Sudhakaran i Risi 2023 (neuronowe programy rozwojowe), Plantec i in. 2024 (ich wersja z plastycznością przez całe życie; szczegółów nie jestem pewien).
- Reguła ze stanem jest w praktyce siecią rekurencyjną, więc konkuruje z transformerem uczącym się w kontekście, którego trenuje się gradientem dużo taniej niż ewolucją.
- Porażka niczego nie wyjaśni: zawinić mogła reguła, ewolucja, rozkład zadań albo budżet.

**B. Dwa systemy: najlepsza baza, ale sama architektura nie jest nowa.**
- Idea pochodzi od McClellanda, McNaughtona i O'Reilly'ego (1995). Realizacje to m.in. DualNet (Pham i in. 2021) i CLS-ER (Arani i in. 2022).
- Najbliżej luki jest praca Sun i in. 2023 (Nature Neuroscience): konsolidować należy tylko to, co poprawia uogólnianie. Nowe może być sprawdzenie tej zasady w sieciach uczących się wielu zadań i powiązanie jej z przydziałem struktury.

**C. ARC-AGI: sprawdzian, nie kierunek.**
- Łatwo utonąć w inżynierii pod ARC: augmentacjach, uczeniu w czasie testu i głosowaniu.
- Małe modele są tam konkurencyjne: TRM (Jolicoeur-Martineau 2025, ok. 7 mln parametrów) i CompressARC (Liao i Gu 2025, bez pretreningu).
- Użyj ARC raz, na końcu.

**Ślepe uliczki:** wzrost na jednym stacjonarnym zadaniu oraz STDP jako droga do szybszego uczenia na GPU.

## 2. Czy sieć powinna sama tworzyć neurony?

**Jako cel sam w sobie to przesąd.** Sieć, która urosła do N neuronów, jest szczególnym przypadkiem sieci o N neuronach, więc wzrost nie zwiększa tego, co da się wyrazić. Twoje 87,6% vs 87,9% to oczekiwany wynik. Sprawdź jednak koszt: ta sama dokładność przy połowie FLOP byłaby realnym zyskiem.

Biologia też nie jest tu mocnym argumentem. Uczenie dorosłej kory to głównie zmiany synaps, a neurogeneza u dorosłych ludzi jest sporna (Sorrells i in. 2018 kontra Boldrini i in. 2018).

Wzrost może pomóc, gdy:
- **nie znasz z góry potrzebnej pojemności**, bo strumień zadań jest otwarty,
- **zadania sobie przeszkadzają**, a nowe jednostki izolują nową wiedzę,
- **liczy się koszt całego życia sieci**, bo mała sieć jest tania na początku,
- **sieć traci plastyczność**; tu często wystarcza odnawianie jednostek (Dohare i in. 2024, Nature; Sokar i in. 2023, ReDo).

W drugim przypadku działa izolacja, nie wzrost. To samo może dać stała sieć z zarezerwowanymi blokami, jak w PackNet (Mallya i Lazebnik 2018). Ten punkt odniesienia jest konieczny.

Rzadkie maski połączeń zwykle nie przyspieszają obliczeń na GPU. Dodawaj i usuwaj całe neurony lub bloki.

## 3. Kierunki, których nie wymieniłeś

1. **Kompilacja pamięci w umiejętność:** destylacja tego, co model umie z przykładami w kontekście, do wag. Pytanie brzmi, ile i jak różnych epizodów potrzeba, by powstała reguła, a nie kopia. To mój faworyt.
2. **Kompozycja i ponowne użycie:** mało przykładów wystarcza, gdy nowe zadanie składa się ze znanych części (Lake i Baroni 2023; Schug i in. 2024).
3. **Różnorodność zadań jako przyczyna uczenia się w kontekście:** Chan i in. 2022, Raventós i in. 2023. Dane mogą znaczyć więcej niż mechanizm.
4. **Utrata plastyczności:** tanie eksperymenty i mocne punkty odniesienia, ale rosnąca konkurencja.

## 4. Pierwszy eksperyment

**Pytanie:** czy *idealny* przydział nowej struktury poprawia konsolidację? Jeśli nie pomaga nawet wyrocznia znająca prawdziwą budowę zadań, nie ma sensu uczyć reguły wzrostu.

**Zadania:** przekształcenia ciągów symboli złożone z 2–3 operacji, np. odwróć, przesuń, podstaw, filtruj.
- Pretrening obejmuje część operacji i złożeń.
- Potem idzie strumień 60 zadań po 16 przykładów.
- Trzy reżimy: nowe złożenia znanych operacji, nowe operacje i mieszanka.
- Test obejmuje nowe wejścia, osobno także dłuższe ciągi.

**Model:** transformer 2–5 mln parametrów. Szybki system to bufor epizodów podawanych w kontekście, a wolny to wagi uczone przez powtórki i destylację.

| Wariant | Co sprawdza |
|---|---|
| Stała sieć o rozmiarze końcowym + powtórki | główny punkt odniesienia |
| Jak wyżej + odnawianie jednostek | czy chodzi o plastyczność |
| Stała sieć z zarezerwowanymi blokami | izolacja bez wzrostu |
| Wzrost w losowych momentach | czy moment ma znaczenie |
| Wzrost sterowany wyrocznią | górna granica pomysłu |

Dodatkowo policz: najbliższego sąsiada, zamrożony model z samym kontekstem i trening łączny na wszystkich zadaniach. Informacja o granicach zadań musi być równa we wszystkich wariantach poza celowo uprzywilejowaną wyrocznią, a bufor i budżet strojenia wszędzie takie same.

**Główna metryka:** średnia dokładność na wszystkich zadaniach po końcu strumienia, przy równych łącznych FLOP i równym limicie pamięci. Pomocniczo mierz zapominanie i liczbę przykładów do 80%.

**Plan i progi** (umowne, zapisz je przed startem):
- **Dni 1–4, test samego sprawdzianu.** Najbliższy sąsiad ma być najwyżej 5 p.p. ponad losowym, trening łączny powyżej 90%, a uczenie sekwencyjne bez powtórek ma tracić co najmniej 20 p.p. Inaczej popraw zadania, nie model.
- **Dni 5–9, pięć wariantów** × 3 reżimy × 10 ziaren, czyli 150 przebiegów. Najpierw zmierz czas jednego; przy 15 minutach wyjdzie ok. 38 godzin.
- **Dni 10–14, tylko jeśli wyrocznia wygra.** Sprawdź prostą regułę, np. „dodaj blok, gdy błąd nie spada mimo powtórek”.

**Porzuć wzrost, jeśli:**
- wyrocznia nie bije najlepszej stałej sieci o co najmniej 5 p.p. w żadnym reżimie z nowymi operacjami (95% przedział ufności różnicy powyżej zera), **lub**
- zarezerwowane bloki dają to samo przy tym samym koszcie; wtedy odkryłeś izolację, nie wzrost, **lub**
- prosta reguła nie bije losowego wzrostu albo odzyskuje mniej niż połowę przewagi wyroczni.

Porażka wzrostu nie kończy projektu. Zostaje pytanie o konsolidację na tym samym stanowisku: zmieniaj liczbę i różnorodność epizodów i szukaj progu, przy którym kopiowanie przechodzi w regułę.

## 5. Jak przestać kręcić się w kółko

Pętla bierze się stąd, że zaczynasz od mechanizmu, a nie od zmierzonej luki. Proponuję takie zasady:

1. **Najpierw luka, potem mechanizm.** Pokaż, gdzie dobrze dostrojony prosty model zawodzi, choć zadanie da się rozwiązać.
2. **Najpierw wyrocznia.** Idealna wersja pomysłu ogranicza to, co da wersja uczona.
3. **Audyt skrótów przed treningiem.** Usuwaj zdania po kolei, mieszaj ich kolejność i trenuj model na samym pytaniu. Jeśli wynik się utrzymuje, zadanie jest wadliwe.
4. **Jedna strona przed eksperymentem:** hipoteza, metryka, próg, warunek porzucenia i to, co ogłosisz przy każdym wyniku. Jeśli negatywny wynik niczego nie uczy, zmień eksperyment.
5. **Limit ratowania:** najwyżej dwie poprawki po porażce, potem koniec.
6. **Zamknięty zbiór testowy:** rodziny zadań, które uruchamiasz raz, na końcu.
7. **Przewiduj, nie tylko porównuj.** „Wzrost pomaga, gdy udział nowych operacji przekracza X” to mocniejszy wynik niż „moja metoda ma +1,2%”.
8. **Dzień z literaturą przed kodem:** pięć najbliższych prac i jedno zdanie, czym się od nich różnisz.

**Na jutro:** napisz generator zadań, najbliższego sąsiada i trening łączny. Wzrostu nie implementuj, dopóki sprawdzian nie przejdzie progów z dni 1–4.
