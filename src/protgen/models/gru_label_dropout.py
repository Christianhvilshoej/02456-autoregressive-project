from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from protgen.data import ProteinDataset
from protgen.data.make_data import IGNORE_INDEX

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

class GRU_dropout(nn.Module):

    def __init__(self, vocab_size=23, embed_dim=8, hidden_size= 128, hidden_layer=2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.GRU = torch.nn.GRU(embed_dim, hidden_size=hidden_size, num_layers=hidden_layer, batch_first=True)
        self.output = nn.Linear(hidden_size, vocab_size)
        self.activation_output = torch.nn.LogSoftmax(dim=-1)
        self.family_embedding = nn.Embedding(4, embed_dim) #4 because 3 family group plus null

    def forward(self, context, family_label):
        x = self.embed(context)
        family_embedding = self.family_embedding(family_label)
        x = x + family_embedding.unsqueeze(1)  #add dimension so it matched x
        hidden_states, final_hidden_state = self.GRU(x)
        logits = self.output(hidden_states)
        probs = self.activation_output(logits)
        return probs

def train_gru_dropout( model, train_loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for x, x_shifted, family_label, _ in train_loader: # x is input and x_shifted  target get also family for protein
        x = x.to(device)
        x_shifted = x_shifted.to(device)
        family_label = family_label.to(device)
        optimizer.zero_grad()
        mask = torch.rand(family_label.shape) < 0.15
        mask = mask.to(device)
        family_label = torch.where(mask, 3, family_label) #3 becasue the null family is 3
        log_probs = model(x, family_label) #masked family
        predictions = log_probs.reshape(-1, log_probs.shape[-1])
        targets = x_shifted.reshape(-1)
        loss = criterion(predictions, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(train_loader)

def evaluate_gru_dropout(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for x, x_shifted, family_label, _ in val_loader:
            x = x.to(device)
            x_shifted = x_shifted.to(device)
            family_label = family_label.to(device)
            log_probs = model(x,family_label)  #masked family
            predictions = log_probs.reshape(-1, log_probs.shape[-1]) #keep last dim and adjust row dim so you get prediction for each token
            targets = x_shifted.reshape(-1) #reshape in one long vector the aminos for all the protein sequence
            loss = criterion(predictions, targets)
            total_loss += loss.item()
    return total_loss / len(val_loader)


if __name__ == "__main__":
    torch.manual_seed(1)
    train_data = ProteinDataset(path_to_data=DATA_DIR / "train.csv")
    val_data = ProteinDataset(path_to_data=DATA_DIR / "val.csv")
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=32, shuffle=False)
    print(f"Training examples: {len(train_data):,}")
    print(f"Training batches per epoch: {len(train_loader):,}")
    device = torch.device("cpu")
    n_epochs = 20
    model = GRU_dropout(
        hidden_size=128,
            hidden_layer=2
        ).to(device)
    checkpoint = torch.load(
        RESULTS_DIR / f"gru_best_final_27_nov.pt",
        map_location=device,
        weights_only=True
    )
    result = model.load_state_dict(checkpoint, strict=False) #since family label is not in the checkpoint it needs to be initialized by itself
    criterion = nn.NLLLoss(ignore_index=IGNORE_INDEX)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    RESULTS_DIR.mkdir(exist_ok=True)
    best_val_loss = float("inf")
    best_path = RESULTS_DIR / f"gru_dropout_lr{1e-3}_h{128}_l{2}.pt"
    for epoch in range(n_epochs):
        loss = train_gru_dropout(model, train_loader, optimizer, criterion, device)
        loss_val = evaluate_gru_dropout(model, val_loader, criterion, device)
        print(
            f"learning rate: {1e-3}, hidden size: {128}, layers: {2}, "
            f"epoch: {epoch+1}, "
            f"training loss: {loss:.4f}, validation loss: {loss_val:.4f}"
        )
        if loss_val < best_val_loss:
            best_val_loss = loss_val
            torch.save(model.state_dict(), best_path)
            print("New best model saved")
