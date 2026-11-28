"""
how well the family predictor does, and the non-deep baseline it has to beat

    train, val = load_splits(splits=("train", "val"))
    table = composition_baseline(train, val)          # one row per prefix-length bin

The baseline says how much of this is aminoacid composition and how much is order. A frozen
backbone linear probe that does not beat a logistic regression on residue frequencies has not
shown that the generator's representation carries family information, but it actually shows
that the residue histogram does
"""

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import Tensor

from protgen.data import ProteinDataset
from protgen.models.mlp import FIRST_RESIDUE, NUM_AA


PREFIX_LENGTHS: tuple[int, ...] = (1, 2, 5, 10, 20, 40, 60, 80, 100) # to make sure baseline and prefix_metrics land in the same bins
FULL_BIN = "full" # appended as a separate row rather than a number, because it is a different quantity
INVERSE_PENALTY: float = 1.0 # so the torch fit below is the same estimator the baseline was first measured with
METRIC_COLUMNS: tuple[str, ...] = ("accuracy", "macro_f1", "mean_p_true", "mean_entropy_bits", "ece") # column order both this table and prefix_metrics emit


def prob_metrics(probs: np.ndarray, y: np.ndarray, *, num_classes: int, n_ece_bins: int = 10) -> dict[str, float]:
    if probs.ndim != 2:
        raise ValueError(f"probs must be (N, C), got {probs.shape}")
    if probs.shape[0] != y.shape[0]:
        raise ValueError(f"probs has {probs.shape[0]} rows but y has {y.shape[0]}")
    predicted = probs.argmax(axis=1)

    # macro F1 by hand over every class
    f1_scores = []
    for c in range(num_classes):
        true_positive = float(((predicted == c) & (y == c)).sum())
        predicted_positive = float((predicted == c).sum())
        actual_positive = float((y == c).sum())
        denominator = predicted_positive + actual_positive
        f1_scores.append(0.0 if denominator == 0 else 2 * true_positive / denominator)

    p_true = probs[np.arange(len(y)), y]
    entropy_bits = -(probs * np.log2(np.clip(probs, 1e-12, None))).sum(axis=1)

    confidence = probs.max(axis=1)
    correct = (predicted == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_ece_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > lo) & (confidence <= hi) if lo > 0 else (confidence <= hi)
        n_in_bin = int(in_bin.sum())
        if n_in_bin:
            ece += n_in_bin / len(y) * abs(correct[in_bin].mean() - confidence[in_bin].mean())

    return dict(accuracy=float(correct.mean()), macro_f1=float(np.mean(f1_scores)),
                mean_p_true=float(p_true.mean()), mean_entropy_bits=float(entropy_bits.mean()),
                ece=float(ece))


def prefix_composition(dataset: ProteinDataset, prefix_len: int | None) -> tuple[np.ndarray, np.ndarray]:
    # residue-frequency vectors of the prefix x_1:i, and the labels that go with them

    tokens: Tensor = dataset.tokens                                   # (N, max_length) int64
    lengths = torch.as_tensor(dataset.lengths, dtype=torch.long)      # (N,)
    labels: Tensor = dataset.labels                                   # (N,)

    if prefix_len is None:
        keep = lengths >= 1
        # (N, max_length) bool: the residue positions of each row, 1 .. L
        position = torch.arange(tokens.size(1))                       # (max_length,)
        in_prefix = (position >= 1) & (position <= lengths.unsqueeze(1))
        window, mask = tokens, in_prefix
    else:
        if prefix_len < 1:
            raise ValueError(f"prefix_len must be >= 1, got {prefix_len}")
        keep = lengths >= prefix_len
        window = tokens[:, 1:prefix_len + 1]                          # (N, i)
        mask = torch.ones_like(window, dtype=torch.bool)

    window, mask = window[keep], mask[keep]
    if window.size(0) == 0:
        raise ValueError(f"no sequence is long enough for prefix_len={prefix_len}")

    is_residue = (window >= FIRST_RESIDUE) & mask                     # (n, w) bool
    residue_idx = (window - FIRST_RESIDUE).clamp(min=0)               # (n, w)
    one_hot = torch.nn.functional.one_hot(residue_idx, NUM_AA) * is_residue.unsqueeze(-1)
    counts = one_hot.sum(dim=1).double()                              # (n, 20)
    frequencies = counts / counts.sum(dim=1, keepdim=True).clamp(min=1.0)
    return frequencies.numpy(), labels[keep].numpy()


def _fit_softmax_regression(x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray, *,
                            num_classes: int, max_iter: int) -> np.ndarray:
    # multinomial logistic regression by LBFGS
    # returns (n_eval, num_classes) probabilities

    features = torch.from_numpy(x_train).double()                 # (n, 20)
    targets = torch.from_numpy(y_train).long()                    # (n,)
    weight = torch.zeros(num_classes, features.size(1), dtype=torch.float64, requires_grad=True)
    bias = torch.zeros(num_classes, dtype=torch.float64, requires_grad=True)

    optimiser = torch.optim.LBFGS([weight, bias], max_iter=max_iter, history_size=20,
                                  tolerance_grad=1e-12, tolerance_change=1e-16,
                                  line_search_fn="strong_wolfe")

    def closure() -> Tensor:
        optimiser.zero_grad()
        logits = features @ weight.T + bias                       # (n, C)
        loss = (F.cross_entropy(logits, targets, reduction="sum")
                + weight.pow(2).sum() / (2.0 * INVERSE_PENALTY))
        loss.backward()
        return loss

    optimiser.step(closure)

    with torch.inference_mode():
        logits = torch.from_numpy(x_eval).double() @ weight.detach().T + bias.detach()
        return F.softmax(logits, dim=1).numpy()                   # (n_eval, C)


def composition_baseline(train: ProteinDataset, evaluate: ProteinDataset, *, seed: int = 0, max_iter: int = 500, log=print) -> pd.DataFrame:
    # baseline: residue composition -> family
    
    num_classes = len(train.fam_to_idx)
    if num_classes != len(evaluate.fam_to_idx):
        raise ValueError("train and evaluate disagree on the number of families")

    bins: list[int | None] = [*PREFIX_LENGTHS, None]
    longest = min(max(train.lengths), max(evaluate.lengths))
    rows = []
    for prefix_len in bins:
        if prefix_len is not None and prefix_len > longest:
            # this bin holds no sequence in this split, so there's nothing to fit
            log(f"  bin {prefix_len:>5} | no sequence is that long (max {longest}), skipping")
            continue
        x_train, y_train = prefix_composition(train, prefix_len)
        x_eval, y_eval = prefix_composition(evaluate, prefix_len)
        probs = _fit_softmax_regression(x_train, y_train, x_eval, num_classes=num_classes, max_iter=max_iter) # (n, C)
        label = FULL_BIN if prefix_len is None else str(prefix_len)
        row = dict(bin_kind="absolute", bin=label, n=int(len(y_eval)), n_train=int(len(y_train)),
                   **prob_metrics(probs, y_eval, num_classes=num_classes))
        rows.append(row)
        log(f"  bin {label:>5} | n {row['n']:5d} | acc {row['accuracy']:.4f}"
            f" | macro-F1 {row['macro_f1']:.4f} | p_true {row['mean_p_true']:.4f}")

    return pd.DataFrame(rows, columns=["bin_kind", "bin", "n", "n_train", *METRIC_COLUMNS])


__all__ = ["FULL_BIN", "METRIC_COLUMNS", "PREFIX_LENGTHS", "composition_baseline", "prefix_composition", "prob_metrics"]
