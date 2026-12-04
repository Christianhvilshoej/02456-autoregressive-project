import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from protgen.data import IGNORE_INDEX, ProteinDataset, total_tokens

ROOT = Path(__file__).resolve().parents[3]   # models -> protgen -> src -> project root

PAD_ID = total_tokens.index("<PAD>")
BOS_ID = total_tokens.index("<BOS>")
EOS_ID = total_tokens.index("<EOS>")

CONTEXT_SIZE = 3


def context_window(tokens, token_shifted, context_size=CONTEXT_SIZE):
    # finder antal sequences
    N = tokens.shape[0]

    # laver en padding tensor med størrelsen (N, context_size - 1) som kun består af padding indexet
    padding = torch.full((N, context_size - 1), PAD_ID, dtype=tokens.dtype)

    # smækker padding tensoren i de to kolonner foran tokensne
    padded_sec = torch.cat([padding, tokens], dim=1)

    # gennemgår 1. akse, med window størrelse "context_size", stepsize 1
    # window j = [tokens[j-2], tokens[j-1], tokens[j]] og skal forudsige tokens[j+1]
    windows = padded_sec.unfold(1, context_size, 1)

    # mask til at fjerne positioner uden target (padding er ikke et target)
    mask = token_shifted != IGNORE_INDEX

    return windows[mask], token_shifted[mask]


class ProteinMLP(nn.Module):
    """Bengio-style neural language model: embedder de 3 forrige tokens og forudsiger den næste."""

    def __init__(self, vocab_size=23, context_size=CONTEXT_SIZE, embed_dim=32, hidden_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.hidden = nn.Linear(context_size * embed_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        x = self.embedding(x)
        x = x.flatten(start_dim=1)
        x = self.hidden(x)
        x = torch.tanh(x)
        return self.output(x)


def make_loader(path, batch_size, shuffle):
    """Byg en DataLoader over (window, target) par i stedet for hele sekvenser."""
    ds = ProteinDataset(path)
    windows, targets = context_window(ds.tokens, ds.tokens_shifted)
    return DataLoader(TensorDataset(windows, targets), batch_size=batch_size, shuffle=shuffle)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss, correct, count = 0.0, 0, 0
    for windows, targets in loader:
        windows, targets = windows.to(device), targets.to(device)
        logits = model(windows)
        total_loss += F.cross_entropy(logits, targets, reduction="sum").item()
        correct += (logits.argmax(dim=-1) == targets).sum().item()
        count += targets.numel()
    loss = total_loss / count
    return {"loss": loss, "ppl": math.exp(loss), "acc": correct / count}


@torch.no_grad()
def generate(model, max_len=127, device="cpu", temperature=1.0):
    """Sample en sekvens token for token ud fra de 3 seneste tokens."""
    model.eval()
    # start med <BOS> og venstre-padding, præcis som under træning
    ctx = [PAD_ID] * (CONTEXT_SIZE - 1) + [BOS_ID]
    tokens = []
    for _ in range(max_len):
        window = torch.tensor([ctx[-CONTEXT_SIZE:]], device=device)
        logits = model(window)[0] / temperature
        # <PAD> og <BOS> må aldrig genereres
        logits[PAD_ID] = -float("inf")
        logits[BOS_ID] = -float("inf")
        nxt = torch.multinomial(logits.softmax(-1), 1).item()
        if nxt == EOS_ID:
            break
        tokens.append(nxt)
        ctx.append(nxt)
    return torch.tensor(tokens)


if __name__ == "__main__":
    train_loader = make_loader(ROOT / "data/train.csv", batch_size=512, shuffle=True)
    val_loader = make_loader(ROOT / "data/val.csv", batch_size=2048, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"using device: {device}")

    model = ProteinMLP().to(device)
    print(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    n_epochs = 10

    for epoch in range(n_epochs):
        model.train()
        train_loss, train_count = 0.0, 0
        for windows, targets in train_loader:
            windows, targets = windows.to(device), targets.to(device)
            logits = model(windows)
            loss = F.cross_entropy(logits, targets)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            train_loss += loss.item() * targets.numel()
            train_count += targets.numel()

        val = evaluate(model, val_loader, device)
        print(f"epoch {epoch + 1:2d}  train {train_loss / train_count:.4f}  "
              f"val {val['loss']:.4f}, ppl {val['ppl']:.2f}, acc {val['acc']:.3f}")

    save_dir = ROOT / "src/protgen/model_weights"
    save_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_dir / "mlp.pt")
