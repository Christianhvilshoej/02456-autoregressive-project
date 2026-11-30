import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results/eval/mlp/eval.csv")

plt.figure(figsize=(7, 4))
plt.scatter(df["length"], df["mean_plddt"], alpha=0.6)

plt.axhline(50, color="orange", linestyle="--")
plt.axhline(70, color="skyblue", linestyle="--")
plt.axhline(90, color="blue", linestyle="--")

plt.xlabel("Sequence length")
plt.ylabel("Mean pLDDT")
plt.ylim(0, 100)
plt.tight_layout()
plt.savefig("results/figures/mlp_length_plddt.png")
plt.show()