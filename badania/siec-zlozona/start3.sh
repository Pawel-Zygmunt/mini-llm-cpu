#!/bin/bash
cd ~/opus-trener/zlozona; mkdir -p wyniki3
P=~/opus-trener/.venv/bin/python
mk() { c=""; for j in "$@"; do set -- $j; c="$c $P etap2.py train $1 $2 wyniki3 > wyniki3/log_$1_$2.txt 2>&1;"; done; echo "$c"; }
tmux new-session -d -s zl3a "bash -c '$(mk "hebb_reset 0" "hebb_imp0 0" "hebb_imp 0" "zlozona3 0" "delta_reset 0")'"
tmux new-session -d -s zl3b "bash -c '$(mk "hebb_reset 1" "hebb_imp0 1" "hebb_imp 1" "zlozona3 1" "delta_reset 1")'"
