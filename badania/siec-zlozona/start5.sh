#!/bin/bash
cd ~/opus-trener/zlozona; mkdir -p wyniki5
P=~/opus-trener/.venv/bin/python; E="DANE=zn200.pt"
r() { echo "$E SZER=$2 GLOWY=$3 $P $1 train $4 $5 wyniki5/$6 2e8 > wyniki5/log_$6_$4_$5.txt 2>&1"; }
mkdir -p wyniki5/w256 wyniki5/w320 wyniki5/tr256
tmux new-session -d -s zl5a "bash -c '$(r etap2.py 320 5 imp_all3 0 w320)'"
tmux new-session -d -s zl5b "bash -c '$(r etap2.py 320 5 imp_all3 1 w320)'"
tmux new-session -d -s zl5c "bash -c '$(r etap2.py 256 4 imp_all3 0 w256); $(r zlozona.py 256 4 transformer 0 tr256)'"
tmux new-session -d -s zl5d "bash -c '$(r etap2.py 256 4 imp_all3 1 w256); $(r zlozona.py 256 4 transformer 1 tr256)'"
