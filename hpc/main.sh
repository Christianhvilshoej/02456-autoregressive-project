#!/bin/bash
### Execute all loading and training in sequence. Run this from project root
#BSUB -q gpuv100
#BSUB -J main
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 6:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -o hpc/logs/main.out
#BSUB -e hpc/logs/main.err

set -eu
source hpc/env.sh

mkdir -p results/phase1
mkdir -p results/phase2
mkdir -p results/phase3

./hpc/train_mlp.sh
./hpc/train_transformer.sh
./hpc/train_cg.sh
./hpc/train_cfg.sh
./hpc/samples.sh
./hpc/eval.sh
