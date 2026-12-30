#!/bin/bash
# Etap 12, powtórka: drugie ziarno dla kluczowych punktów + tańszy transformer d96
cd ~/opus-trener/zlozona; P=~/opus-trener/.venv/bin/python; export TORCHINDUCTOR_COMPILE_THREADS=1
tf() { env SEED=$5 $P dlugi.py tf tf_d$1_T$4$6 $1 $2 $3 $4 > log12_tf_d$1_T$4$6.txt 2>&1; }
env BPE_DIR=dane/bpe_pg/ WYN=wyniki12 $P etap11.py train hr_d192_s1 hr muon 0 1 2e8 > log12_hr_d192_s1.txt 2>&1 && $P dlugi.py ocen hr_d192_s1 >> log12_hr_d192_s1.txt 2>&1 &
tf 128 4 2 256 1 _s1 & tf 128 4 2 1024 1 _s1 & tf 96 4 2 256 0 "" & tf 96 4 2 1024 0 "" & wait
echo KONIEC12b > log12b_koniec.txt
