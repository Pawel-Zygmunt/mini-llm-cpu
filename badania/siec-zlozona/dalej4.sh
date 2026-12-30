#!/bin/bash
# czeka na 4 wyniki 60M, wybiera lepszy wariant impulsowy (średnia BPC ziaren), puszcza go na 200M
cd ~/opus-trener/zlozona; P=~/opus-trener/.venv/bin/python
while [ $(ls wyniki4/*.json 2>/dev/null | wc -l) -lt 4 ]; do sleep 20; done
W=$($P -c "
import json
b=lambda w: sum(json.load(open(f'wyniki4/{w}_{s}.json'))['krzywa'][-1]['bpc'] for s in (0,1))
print(min(['imp_all1','imp_all3'], key=b))")
echo "wybrany $W" > wyniki4_200/wybor.txt
for s in 0 1; do tmux new-session -d -s zl4w$s "bash -c 'DANE=zn200.pt $P etap2.py train $W $s wyniki4_200 2e8 > wyniki4_200/log_${W}_$s.txt 2>&1'"; done
