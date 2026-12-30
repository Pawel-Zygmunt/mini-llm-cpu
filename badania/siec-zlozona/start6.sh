#!/bin/bash
cd ~/opus-trener/zlozona; mkdir -p wyniki6/w448 wyniki6/hr448 wyniki6/hr320
P=~/opus-trener/.venv/bin/python; E="DANE=zn200.pt"
r() { echo "$E SZER=$1 GLOWY=$2 $P etap2.py train $3 $4 wyniki6/$5 2e8 > wyniki6/log_$5_$3_$4.txt 2>&1"; }
tmux new-session -d -s zl6a "bash -c '$(r 448 7 imp_all3 0 w448)'"
tmux new-session -d -s zl6b "bash -c '$(r 448 7 imp_all3 1 w448)'"
tmux new-session -d -s zl6c "bash -c '$(r 448 7 hebb_reset 0 hr448)'"
tmux new-session -d -s zl6d "bash -c '$(r 448 7 hebb_reset 1 hr448)'"
tmux new-session -d -s zl6e "bash -c '$(r 320 5 hebb_reset 0 hr320); $(r 320 5 hebb_reset 1 hr320)'"
