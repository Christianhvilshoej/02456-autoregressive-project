import csv
from pathlib import Path

import torch
from protgen.models.rnn import GRU
from protgen.models.sampling import sample_gru

ROOT = Path(__file__).resolve().parents[3] #move upwords 3 times
CHECKPOINT_PATH = ROOT / "results" / "gru_best_final_27_nov.pt"
model = GRU(
    vocab_size=23,
    embed_dim=8,
    hidden_size=128,
    hidden_layer=2
)
checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(checkpoint)
model.eval()
proteins = sample_gru(model, num_sequences=20) #get 20 protein
print("generated proteins:", len(proteins))
print("protein lengths:", [len(p) for p in proteins]) #see lenght each protein
OUTPUT_PATH = ROOT / "results" / "sequences" / "gru_unguided_samples.csv" #save in cvs
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as file: #write
    writer = csv.writer(file)
    writer.writerow(["sequence"])
    for protein in proteins:
        writer.writerow([protein])