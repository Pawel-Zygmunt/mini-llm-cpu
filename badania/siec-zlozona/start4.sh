#!/bin/bash
cd ~/opus-trener/zlozona; mkdir -p wyniki4 wyniki4_200
P=~/opus-trener/.venv/bin/python
tmux new-session -d -s zl4a "bash -c '$P etap2.py train imp_all1 0 wyniki4 > wyniki4/log_imp_all1_0.txt 2>&1; $P etap2.py train imp_all3 0 wyniki4 > wyniki4/log_imp_all3_0.txt 2>&1'"
tmux new-session -d -s zl4b "bash -c '$P etap2.py train imp_all1 1 wyniki4 > wyniki4/log_imp_all1_1.txt 2>&1; $P etap2.py train imp_all3 1 wyniki4 > wyniki4/log_imp_all3_1.txt 2>&1'"
tmux new-session -d -s zl4c "bash -c 'DANE=zn200.pt $P zlozona.py train transformer 0 wyniki4_200 2e8 > wyniki4_200/log_transformer_0.txt 2>&1; DANE=zn200.pt $P etap2.py train hebb_reset 0 wyniki4_200 2e8 > wyniki4_200/log_hebb_reset_0.txt 2>&1'"
tmux new-session -d -s zl4d "bash -c 'DANE=zn200.pt $P zlozona.py train transformer 1 wyniki4_200 2e8 > wyniki4_200/log_transformer_1.txt 2>&1; DANE=zn200.pt $P etap2.py train hebb_reset 1 wyniki4_200 2e8 > wyniki4_200/log_hebb_reset_1.txt 2>&1'"
