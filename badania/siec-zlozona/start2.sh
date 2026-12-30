#!/bin/bash
cd ~/opus-trener/zlozona; mkdir -p wyniki2
P=~/opus-trener/.venv/bin/python
cmd=""; for w in hebb_par delta delta_imp zlozona2; do for s in 0 1; do cmd="$cmd $P etap2.py train $w $s wyniki2 > wyniki2/log_${w}_${s}.txt 2>&1;"; done; done
tmux new-session -d -s zl2 "bash -c '$cmd'"
