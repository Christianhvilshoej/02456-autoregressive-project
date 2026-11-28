#!/bin/sh
#BSUB -q gpuv100
#BSUB -J train
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 3:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -o hpc/logs/train.out
#BSUB -e hpc/logs/train.err

# Submit your training run to a GPU queue:   bsub < hpc/train.sh
#
# Uncomment the #BSUB -u/-B/-N lines to be emailed when the job starts and ends.
##BSUB -u <EMAIL_ADDRESS>
##BSUB -B
##BSUB -N

set -eu
cd "${LS_SUBCWD:-$(dirname "$0")/..}"   # bsub < runs a copy from ~/.lsbatch; LS_SUBCWD is where it was submitted
source hpc/env.sh   # uv on the PATH, caches off the home quota

# Everything Phase 1 needs: the architectures, a hyperparameter sweep, the MLP context ablation.
# Subsets:  bsub -env "all, MODELS=gru, BEST=gru" < hpc/train.sh
#
# The seven Phase 2 heads on one frozen generator instead:
#
#     bsub -env "all, BACKBONE=lstm_s0" -W 0:45 -J train_head \
#          -o hpc/logs/train_head.out -e hpc/logs/train_head.err < hpc/train.sh
#
# Mode selection is by which variable is set, with BACKBONE being the Phase 2 heads and SEED the
# seeded architecture study. the head seeds are SEEDS and JUDGE_SEED. BACKBONE has no default on purpose,
# because the generator is whatever run the Phase 1 architecture study picks, and a default would
# train seven heads on the wrong one.
BACKBONE="${BACKBONE:-}"
if [ -n "$BACKBONE" ]; then
    if [ -n "${SEED:-}" ]; then
        echo "BACKBONE and SEED are different modes: unset one (head seeds are SEEDS/JUDGE_SEED)" >&2
        exit 1
    fi
    DRY_RUN="${DRY_RUN:-}"
    EPOCHS="${EPOCHS:-20}"
    SEEDS="${SEEDS:-0 1 2}"
    KINDS="${KINDS:-linear mlp}"     # linear first since it is the baseline
    JUDGE_KIND="${JUDGE_KIND:-mlp}"  # held-out head B, which is a different kind and a different seed from head A
    JUDGE_SEED="${JUDGE_SEED:-7}"

    if [ ! -f "runs/$BACKBONE/best.pt" ]; then
        if [ -n "$DRY_RUN" ]; then
            echo "note: runs/$BACKBONE/best.pt is missing; continuing because DRY_RUN is set" >&2
        else
            echo "runs/$BACKBONE/best.pt not found: train the generator first (hpc/train.sh)" >&2
            exit 1
        fi
    fi

    # one head run (kind, seed, run name)
    train_one() {
        KIND="$1"; HEAD_SEED="$2"; RUN="$3"
        if [ -f "runs/$RUN/.complete" ]; then
            echo "== $RUN: already complete, skipping"
            return 0
        fi
        echo "== training $RUN: $KIND head, seed $HEAD_SEED, on frozen $BACKBONE"
        ${DRY_RUN:+echo} uv run python train_head.py \
            --backbone "$BACKBONE" --kind "$KIND" --seed "$HEAD_SEED" \
            --epochs "$EPOCHS" --run-name "$RUN"
        [ -n "$DRY_RUN" ] || touch "runs/$RUN/.complete"
    }

    for KIND in $KINDS; do
        for HEAD_SEED in $SEEDS; do
            train_one "$KIND" "$HEAD_SEED" "${BACKBONE}_head_${KIND}_s${HEAD_SEED}"
        done
    done

    train_one "$JUDGE_KIND" "$JUDGE_SEED" "${BACKBONE}_head_judge_s${JUDGE_SEED}"

    echo "Done. Seven heads in runs/${BACKBONE}_head_*/{head.pt,history.csv}"
    echo "Next, on the LOGIN node (CPU, minutes, no GPU):"
    echo "uv run python train_head.py --composition-baseline"
    exit 0
fi

# if SEED is set, then section1 is a 3-seed study with one submission per seed
# if SEED is unset, then this runs the Phase1 script
SEED="${SEED:-}"
SFX="${SEED:+_s$SEED}"                # suffixes every seeded run name
SEED_ARG="${SEED:+--seed $SEED}"
if [ -n "$SEED" ]; then PHASE1=0; else PHASE1=1; fi

SWEEP="${SWEEP:-$PHASE1}"
ABLATION="${ABLATION:-$PHASE1}"
SAMPLE="${SAMPLE:-$PHASE1}"

# 1. the architectures, all at the same settings, and 256 samples from each
MODELS="${MODELS:-mlp rnn gru lstm transformer}"
for M in $MODELS; do
    RUN="$M$SFX"
    # resume on requeue
    if [ -n "$SEED" ] && [ -f "runs/$RUN/.complete" ]; then
        echo "== $RUN: already complete, skipping"
        continue
    fi
    echo "== training $RUN"
    uv run python train.py --model "$M" $SEED_ARG ${SEED:+--run-name "$RUN"}
    [ -z "$SEED" ] || touch "runs/$RUN/.complete"
    [ "$SAMPLE" = 0 ] || uv run python generate.py --run "$RUN" --num 256
done

# 2. sweep one model, one setting at a time. Not sampled: these are for the validation table.
if [ "$SWEEP" != 0 ]; then
    BEST="${BEST:-gru}"
    echo "== sweep on $BEST"
    uv run python train.py --model "$BEST" $SEED_ARG --lr 3e-4        --run-name "${BEST}_lr3e-4$SFX"
    uv run python train.py --model "$BEST" $SEED_ARG --lr 3e-3        --run-name "${BEST}_lr3e-3$SFX"
    uv run python train.py --model "$BEST" $SEED_ARG --hidden-dim 128 --run-name "${BEST}_h128$SFX"
    uv run python train.py --model "$BEST" $SEED_ARG --hidden-dim 512 --run-name "${BEST}_h512$SFX"
    uv run python train.py --model "$BEST" $SEED_ARG --dropout 0.3    --run-name "${BEST}_do0.3$SFX"
    uv run python train.py --model "$BEST" $SEED_ARG --num-layers 3   --run-name "${BEST}_L3$SFX"
fi

# 3. what a wider fixed window buys the MLP
if [ "$ABLATION" != 0 ]; then
    for C in 5 10 20; do
        echo "== mlp context $C"
        uv run python train.py --model mlp $SEED_ARG --context "$C" --run-name "mlp_ctx$C$SFX"
    done
fi

echo "Done. Results in runs/<name>/, samples in results/sequences/"
