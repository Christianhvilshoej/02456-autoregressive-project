#!/bin/bash
#BSUB -q gpuv100
#BSUB -J train_cg
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 6:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -o hpc/logs/train_cg.out
#BSUB -e hpc/logs/train_cg.err

# Phase 2: train the cg generator.   bsub < hpc/train_cg.sh

set -eu
cd "${LS_SUBCWD:-$PWD}"
source hpc/env.sh

nvidia-smi --query-gpu=name --format=csv,noheader || true
uv run python src/protgen/models/train_CG.py --mode train --epochs 50
