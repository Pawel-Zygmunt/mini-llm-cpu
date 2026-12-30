#!/bin/bash
# Etap 12 w dwóch turach (serwer ma 15 GB RAM)
cd ~/opus-trener/zlozona; P=~/opus-trener/.venv/bin/python; export TORCHINDUCTOR_COMPILE_THREADS=1
tf() { $P dlugi.py tf tf_d$1_T$4 $1 $2 $3 $4 > log12_tf_d$1_T$4.txt 2>&1; }
nasza() { env BPE_DIR=dane/bpe_pg/ WYN=wyniki12 SZER=$2 $P etap11.py train $1 $3 muon 0 0 2e8 > log12_$1.txt 2>&1 && SZER=$2 $P dlugi.py ocen $1 >> log12_$1.txt 2>&1; }
nasza hr_d192 192 hr & nasza imp_d192 192 imp & nasza hr_d320 320 hr & tf 128 4 2 256 & tf 192 6 3 256 & wait
tf 128 4 2 1024 & tf 128 4 2 2048 & tf 192 6 3 1024 & tf 192 6 3 2048 & wait
echo KONIEC12 > log12_koniec.txt
