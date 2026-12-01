from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch.utils.data import DataLoader

from protgen.data import ProteinDataset
from protgen.models.gru import GRU
from protgen.models.gru_family_classifier import GRUClassifier, evaluate_classifier

ROOT = Path(__file__).resolve().parents[3]


def main():
    device = torch.device("cpu")
    val_data = ProteinDataset(path_to_data=ROOT / "data" / "val.csv")
    val_loader = DataLoader(val_data, batch_size=32, shuffle=False)

    checkpoints = {
        "Pretrained GRU": ROOT / "results" / "pretrained_gru_classifier_best.pt",
        "Random GRU": ROOT / "results" / "random_gru_classifier_best.pt",
    }

    fractions = [0.1, 0.25, 0.5, 0.75, 1.0]
    rows = []

    for model_name, checkpoint_path in checkpoints.items():
        if not checkpoint_path.exists():
            print(f"Skipping {model_name}: checkpoint not found at {checkpoint_path}")
            continue
        model = GRUClassifier(GRU(hidden_size=128, hidden_layer=2)).to(device)
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint)

        for fraction in fractions:
            loss, accuracy = evaluate_classifier(
                model, val_loader, device, fraction_of_sequence_parts=fraction
            )
            rows.append({
                "model": model_name,
                "split": "val",
                "fraction": fraction,
                "loss": loss,
                "accuracy": accuracy,
            })
            print(
                f"{model_name} | Fraction {fraction} "
                f"validation loss: {loss:.4f} accuracy: {accuracy:.4f}"
            )

    if not rows:
        raise FileNotFoundError("No classifier checkpoints found, train a classifier first.")

    output_dir = ROOT / "results" / "classifier"
    output_dir.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    csv_path = output_dir / "validation_results_random_pretrained_gru.csv"
    results.to_csv(csv_path, index=False)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for model_name, model_results in results.groupby("model", sort=False):
        ax.plot(
            model_results["fraction"] * 100,
            model_results["accuracy"] * 100,
            marker="o",
            label=model_name,
        )
    ax.axhline(100 / 3, color="gray", linestyle="--", label="Baseline (33.3%)")
    ax.set(
        xlabel="Fraction of sequence observed (%)",
        ylabel="Validation accuracy (%)",
        title="Protein family classification with frozen GRU features",
        xticks=[fraction * 100 for fraction in fractions],
        ylim=(0, 102),
    )
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    plot_path = output_dir / "validation_accuracy.png"
    fig.savefig(plot_path, dpi=200)
    plt.close(fig)
    print(f"Saved results: {csv_path}")
    print(f"Saved plot: {plot_path}")


if __name__ == "__main__":
    main()