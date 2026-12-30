#!/bin/bash
cd ~/opus-trener/zlozona; mkdir -p wyniki
P=~/opus-trener/.venv/bin/python
run() { s=$1; shift; cmd=""; for j in "$@"; do set -- $j; cmd="$cmd $P zlozona.py train $1 $2 wyniki > wyniki/log_$1_$2.txt 2>&1;"; done; tmux new-session -d -s $s "bash -c '$cmd'"; }
run zl_a "zlozona 0"
run zl_b "zlozona 1"
run zl_c "lif_hebb 0" "lif_hebb_kara 0" "tanh 0" "tanh 1"
run zl_d "lif_hebb 1" "lif_hebb_kara 1" "lif 0" "lif 1" "transformer 0" "transformer 1"
