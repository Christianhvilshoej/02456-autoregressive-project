from pathlib import Path

import torch
from torch.nn import init
import torch.nn.functional as F
from torch import device, nn
from torch.utils.data import DataLoader

from protgen.data import ProteinDataset
from protgen.data.make_data import IGNORE_INDEX
from protgen.models.gru import GRU


class GRUClassifier(nn.Module):
    def __init__(self, pretrained_gru: GRU, num_families = 3):
        super(GRUClassifier, self).__init__()
        self.embed = pretrained_gru.embed
        self.embed.requires_grad_(False) 
        self.pretrained_gru = pretrained_gru.GRU
        self.pretrained_gru.requires_grad_(False) # freeze weights of the pretrained GRU
        self.family_clasification_head = nn.Linear(self.pretrained_gru.hidden_size, num_families) 
        self.classification_head_output = torch.nn.LogSoftmax(dim=-1)

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict,
        missing_keys, unexpected_keys, error_msgs,
    ):
        for key in list(state_dict):
            if key.startswith(prefix + "pretrained_rnn."):
                new_key = prefix + "pretrained_gru." + key[len(prefix + "pretrained_rnn."):]
                state_dict[new_key] = state_dict.pop(key)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        )

    def forward(self, x, lengths_of_sequence_parts=None):
        if lengths_of_sequence_parts is None:
            lengths_of_sequence_parts = (x != 0).sum(dim=1) # length of each sequence excluding padding
        x=self.embed(x)
        hidden_states, _ = self.pretrained_gru(x)
        end_of_sequences = lengths_of_sequence_parts - 1
        final_hidden_state = hidden_states[range(hidden_states.size(0)), end_of_sequences] # select the hidden state correlated to the end of sequences
        logits = self.family_clasification_head(final_hidden_state)
        probs = self.classification_head_output(logits)
        return probs

def train_classifier( model, train_loader, optimizer, device):
    criterion = nn.NLLLoss()
    model.train()
    total_loss, correct, n = 0, 0, 0
    for x, _, y, lengths in train_loader:
        x = x.to(device)
        y = y.to(device)
        # generate radom lengths of sequences for each sequence in the batch
        random_lengths_of_sequence_parts=[torch.randint(1, int(length)+1, (1,)).item() + 1 for length in lengths]
        random_lengths_of_sequence_parts_tensor = torch.tensor(random_lengths_of_sequence_parts, device=device)
        log_probs = model(x, random_lengths_of_sequence_parts_tensor)
        targets = y.reshape(-1)
        loss = criterion(log_probs, targets)
        optimizer.zero_grad()
        loss.backward() # compute gradients
        optimizer.step() # take an optimization step
        total_loss += loss.item()
        correct += (log_probs.argmax(-1) == y).sum().item()
        n += len(y)
    return total_loss / len(train_loader), correct / n


def evaluate_classifier(model, val_loader, device, fraction_of_sequence_parts=1.0):
    criterion = nn.NLLLoss()
    model.eval()
    total_loss, correct, n = 0, 0, 0
    with torch.no_grad():
        for x, _, y, lengths in val_loader:
            x = x.to(device)
            y = y.to(device)
            lengths_of_sequence_parts = (lengths.to(device) * fraction_of_sequence_parts).long() + 1#take only fraction of the sequence
            log_probs = model(x, lengths_of_sequence_parts)
            targets = y.reshape(-1)
            loss = criterion(log_probs, targets)
            total_loss += loss.item()
            correct += (log_probs.argmax(-1) == y).sum().item()
            n += len(y)
    return total_loss / len(val_loader), correct / n

if __name__ == "__main__":

    torch.manual_seed(0)
    gru = GRU(hidden_size=128, hidden_layer=2)

    ROOT = Path(__file__).resolve().parents[3]
    DATA_DIR = ROOT / "data"
    RESULTS_DIR = ROOT / "results"

    device = torch.device("cpu")
    gru.load_state_dict(torch.load(RESULTS_DIR / "gru_best_final_27_nov.pt", map_location=device, weights_only=True))

    train_data = ProteinDataset(path_to_data=DATA_DIR / "train.csv")
    val_data = ProteinDataset(path_to_data=DATA_DIR / "val.csv")
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=32, shuffle=False)

    print(f"Training examples: {len(train_data):,}")
    print(f"Training batches per epoch: {len(train_loader):,}")
    
    model = GRUClassifier(gru).to(device)
    criterion = nn.NLLLoss(ignore_index=IGNORE_INDEX)
    optimizer = torch.optim.Adam(model.family_clasification_head.parameters(), lr=1e-3)
    n_epochs = 10
    RESULTS_DIR.mkdir(exist_ok=True)
    best_val_loss = float("inf")
    #best_path = RESULTS_DIR / "pretrained_gru_classifier_best.pt"
    best_path = RESULTS_DIR / "random_gru_classifier_best.pt"
    for epoch in range(n_epochs):
        loss, acc = train_classifier(model, train_loader, optimizer, device)
        loss_val, acc_val = evaluate_classifier(model, val_loader, device)
        if loss_val < best_val_loss:
            best_val_loss = loss_val
            torch.save(model.state_dict(), best_path)
        print(f"Epoch {epoch + 1 }/{n_epochs} training loss: {loss:.4f} accuracy: {acc:.4f}")
        print(f"Epoch {epoch + 1 }/{n_epochs} validation loss: {loss_val:.4f} accuracy: {acc_val:.4f}")

    torch.save(model.state_dict(), RESULTS_DIR / "pretrained_gru_classifier.pt")
    #torch.save(model.state_dict(), RESULTS_DIR / "random_gru_classifier.pt")
    checkpoint = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint)
    best_loss, best_acc = evaluate_classifier(model, val_loader, device)
    print(f"Reloaded checkpoint validation loss: {best_loss:.4f} accuracy: {best_acc:.4f}")