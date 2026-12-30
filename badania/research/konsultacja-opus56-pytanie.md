Jestem niezależnym badaczem. Interesuje mnie neuroplastyczność w sztucznych sieciach: sieć, która sama organizuje swoją strukturę (dodaje i usuwa neurony i połączenia), uczy się nowych zadań z bardzo małej liczby przykładów, uczy się ciągle bez zapominania starych umiejętności i zużywa mało obliczeń. Chcę zrobić coś naprawdę nowego, a nie powtarzać znane wyniki. Mam jedną kartę RTX 5090 i PyTorch/JAX.

Co już sprawdziłem w swoich eksperymentach:
- Sieci impulsowe (LIF, STDP): nie dały przewagi w szybkości uczenia. Rozumiem, że ich zaleta to głównie energia na sprzęcie neuromorficznym.
- Wzrost sieci (dodawanie neuronów, przepinanie połączeń) na tym samym zadaniu: wynik praktycznie równy sieci stałej (87,6% vs 87,9%).
- Szybka pamięć epizodyczna (zapis z jednego pokazu i kopiowanie odpowiedzi) zadziałała najlepiej, ale to raczej pamięć niż uczenie się nowej umiejętności.
- Kilka moich „sukcesów” w zadaniach na wnioskowanie okazało się skrótem: odpowiedź dało się wyczytać z jednego zdania, a gdy skrót znikał, wynik spadał do poziomu losowego.
- Mam wrażenie, że kręcę się w kółko: wymyślam mechanizm ręcznie, a potem prosty punkt odniesienia robi to samo.

Moje obecne pomysły na kierunek:
A. Meta-uczenie lokalnej reguły plastyczności i wzrostu (mała wspólna reguła sterująca zmianą wag oraz dodawaniem/dzieleniem/usuwaniem neuronów), szukanej strategiami ewolucyjnymi na wielu rodzinach zadań proceduralnych, ocenianej na rodzinach nigdy nie widzianych. Porównanie z tą samą regułą bez wzrostu.
B. Układ dwóch systemów: szybki magazyn (jak hipokamp) i wolna konsolidacja (jak kora), ze wzrostem struktury przy konsolidacji i odnawianiem nieużywanych jednostek.
C. Zewnętrzny sprawdzian, np. ARC-AGI (nowe zadanie z 2–4 przykładów), żeby nie porównywać się tylko do siebie.

Proszę o:
1. Szczerą ocenę: który kierunek ma największą szansę na prawdziwy, nowy wynik naukowy, a który jest ślepą uliczką i dlaczego.
2. Czy w ogóle jest sens, by sieć sama tworzyła neurony, czy to przesąd biologiczny? Kiedy wzrost struktury może realnie pomóc (np. ciągła nauka wielu zadań, a nie jedno zadanie)?
3. Kierunki, których nie wymieniłem, a które Twoim zdaniem są bardziej obiecujące.
4. Konkretny pierwszy eksperyment na 1–2 tygodnie na jednej karcie: zadania, punkty odniesienia, metryka i kryterium porzucenia pomysłu.
5. Jak zaprojektować badania, żeby przestać się kręcić w kółko.

Odpowiedz po polsku, konkretnie, bez lania wody. Jeśli powołujesz się na prace, podaj autorów i rok, a zaznacz, jeśli nie jesteś pewien.
