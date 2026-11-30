from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from protgen.data import ProteinDataset
from protgen.data.make_data import IGNORE_INDEX

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

class GRU(nn.Module):

    def __init__(self, vocab_size=23, embed_dim=8, hidden_size= 64, hidden_layer=1):
        super(GRU, self).__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.GRU = torch.nn.GRU(embed_dim, hidden_size=hidden_size, num_layers=hidden_layer, batch_first=True)
        self.output = nn.Linear(hidden_size, vocab_size)
        self.activation_output = torch.nn.LogSoftmax(dim=-1)

    def forward(self, context):
        x = self.embed(context)
        hidden_states, final_hidden_state = self.GRU(x)
        logits = self.output(hidden_states)
        probs = self.activation_output(logits)
        return probs

def train_rnn( model, train_loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for x, x_shifted, _, _ in train_loader: # x is input and x_shifted  target
        x = x.to(device)
        x_shifted = x_shifted.to(device)
        optimizer.zero_grad()
        log_probs = model(x)
        predictions = log_probs.reshape(-1, log_probs.shape[-1])
        targets = x_shifted.reshape(-1)
        loss = criterion(predictions, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(train_loader)

def evaluate_rnn(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for x, x_shifted, _, _ in val_loader:
            x = x.to(device)
            x_shifted = x_shifted.to(device)
            log_probs = model(x)
            predictions = log_probs.reshape(-1, log_probs.shape[-1]) #keep last dim and adjust row dim so you get prediction for each token
            targets = x_shifted.reshape(-1) #reshape in one long vector the aminos for all the protein sequence
            loss = criterion(predictions, targets)
            total_loss += loss.item()
    return total_loss / len(val_loader)

if __name__ == "__main__":
    train_data = ProteinDataset(path_to_data=DATA_DIR / "train.csv")
    val_data = ProteinDataset(path_to_data=DATA_DIR / "val.csv")
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=32, shuffle=False)
    print(f"Training examples: {len(train_data):,}")
    print(f"Training batches per epoch: {len(train_loader):,}")
    device = torch.device("cpu")
    torch.manual_seed(0)
    learning_rates = [0.001, 0.0003]
    hidden_sizes = [64, 128]
    hidden_layers = [1, 2]
    results = []
    n_epochs = 20
    for lr in learning_rates:
        for hidden_size in hidden_sizes:
            for num_layers in hidden_layers:
                model = GRU(
                    hidden_size=hidden_size,
                    hidden_layer=num_layers
                ).to(device)
                criterion = nn.NLLLoss(ignore_index=IGNORE_INDEX)
                optimizer = torch.optim.Adam(model.parameters(), lr= lr)
                RESULTS_DIR.mkdir(exist_ok=True)
                best_val_loss = float("inf")
                best_path = RESULTS_DIR / f"gru_lr{lr}_h{hidden_size}_l{num_layers}.pt"
                for epoch in range(n_epochs):
                    loss = train_rnn(model, train_loader, optimizer, criterion, device)
                    loss_val = evaluate_rnn(model, val_loader, criterion, device)
                    print(
                        f"learning rate: {lr}, hidden size: {hidden_size}, layers: {num_layers}, "
                        f"epoch: {epoch+1}, "
                        f"training loss: {loss:.4f}, validation loss: {loss_val:.4f}"
                    )
                    if loss_val < best_val_loss:
                        best_val_loss = loss_val
                        best_epoch = epoch+1
                        torch.save(model.state_dict(), best_path)
                results.append({
                    "lr": lr,
                    "hidden_size": hidden_size,
                    "num_layers": num_layers,
                    "best_epoch": best_epoch,
                    "val_loss": best_val_loss
                })
    results.sort(key=lambda x: x["val_loss"])
    best = results[0]
    print("\nall results:")
    for result in results:
        print(result)

    print("\nbest result:")
    print(best)

    # Best GRU configuration from validation tuning:
    # Learning rate: 0.001
    # Hidden size: 128
    # GRU layers: 2
    # Best epoch: 17
    # Validation loss: 1.5211