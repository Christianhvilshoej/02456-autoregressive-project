from pathlib import Path

import torch
from torch.utils.data import DataLoader

from protgen.data import ProteinDataset
from protgen.models.gru import GRU
from protgen.models.gru_family_classifier import (
    GRUClassifier,
    evaluate_classifier,
)

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

device = torch.device("cpu")

gru = GRU(hidden_size=128, hidden_layer=2)
model = GRUClassifier(gru).to(device)

#checkpoint = torch.load(RESULTS_DIR / "pretrained_gru_classifier_best.pt", map_location=device, weights_only=True)
checkpoint = torch.load(RESULTS_DIR / "random_gru_classifier_best.pt", map_location=device, weights_only=True)
model.load_state_dict(checkpoint)

val_data = ProteinDataset(path_to_data=DATA_DIR / "val.csv")
val_loader = DataLoader(val_data, batch_size=32, shuffle=False)

for fraction in [ 0.1, 0.25, 0.5, 0.75, 1.0]:
    loss_val, acc_val = evaluate_classifier(model, val_loader, device, fraction_of_sequence_parts=fraction)
    print(f"Fraction {fraction} validation loss: {loss_val:.4f} accuracy: {acc_val:.4f}")