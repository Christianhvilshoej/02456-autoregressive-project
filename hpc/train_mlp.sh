#!/bin/bash
#BSUB -q gpuv100
#BSUB -J train_mlp
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 6:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -o hpc/logs/train_mlp.out
#BSUB -e hpc/logs/train_mlp.err

# Phase 1: train the mlp next token predictor.   bsub < hpc/train_mlp.sh


set -eu
cd "${LS_SUBCWD:-$PWD}"
source hpc/env.sh

nvidia-smi --query-gpu=name --format=csv,noheader || true
uv run python src/protgen/models/train_mlp.py