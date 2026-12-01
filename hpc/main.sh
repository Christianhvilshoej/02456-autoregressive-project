#!/bin/bash
### Execute all loading and training in sequence. Run this from project root
#BSUB -q gpul40s
#BSUB -J main
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 1:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -R "span[hosts=1]"
#BSUB -o hpc/logs/main.out
#BSUB -e hpc/logs/main.err

set -eu
cd "${LS_SUBCWD:-$PWD}"
source hpc/env.sh
RUN_EVAL="${RUN_EVAL:-0}"
nvidia-smi --query-gpu=name --format=csv,noheader || true
mkdir -p results/phase1
mkdir -p results/phase2
mkdir -p results/phase3
mkdir -p hpc/logs
mkdir -p results/phase1/sequences

echo "phase 1-mlp"
./hpc/train_mlp.sh 

echo "phase 1-transformer"
./hpc/train_transformer.sh

echo "phase 2"
./hpc/train_cg.sh

echo "phase 3"
./hpc/train_cfg.sh

echo "===== sampling"
./hpc/samples.sh

if [ "$RUN_EVAL" = "1" ]; then
    echo "ESMFold"
    ./hpc/eval.sh
    echo "structural comparison"
    ./hpc/compare.sh
else
    echo "No eval in this run"
fi
