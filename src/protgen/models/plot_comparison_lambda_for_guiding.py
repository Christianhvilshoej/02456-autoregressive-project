from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parents[3]
    output_dir = ROOT / "results" / "compare_lambda_for_guiding"
    target_family = "HPr"

    results = pd.read_csv(output_dir / f"{target_family}_summary.csv")
    results = results.sort_values("guidance_level")

    axis = results.plot(
        x="guidance_level",
        y=["target_family_rate", "mean_target_family_probability"],
        marker="o",
        ylim=(0, 1.05),
        title=f"Classifier guidance towards {target_family}",
        xlabel="Guidance strength (lambda)",
        ylabel="Score",
    )
    axis.legend(["Target-family prediction rate", "Mean target-family probability"])
    plt.tight_layout()
    plt.savefig(output_dir / f"{target_family}_guidance.png", dpi=200)
    plt.show()