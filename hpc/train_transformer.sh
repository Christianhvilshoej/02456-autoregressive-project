#!/bin/bash
#BSUB -q gpuv100
#BSUB -J train_transformer
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 2:30
#BSUB -R "rusage[mem=8GB]"
#BSUB -o hpc/logs/train.out
#BSUB -e hpc/logs/train.err

# Submit your training run to a GPU queue:   bsub < hpc/train.sh
# Run this from proj root

set -eu
cd "${LS_SUBCWD:-$PWD}"
source hpc/env.sh
nvidia-smi --query-gpu=name --format=csv,noheader || true
echo "starting phase 1"
echo "training transformer"
uv run python src/protgen/models/Transformer_train.py

