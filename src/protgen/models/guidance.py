from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from protgen.data import FAMILIES, IGNORE_INDEX, ProteinDataset, special_tokens, total_tokens
from protgen.models.RNN_v import ProteinRNN

ROOT = Path(__file__).resolve().parents[3]
WEIGHTS = ROOT / "src/protgen/model_weights"

PAD_ID = total_tokens.index("<PAD>")
BOS_ID = total_tokens.index("<BOS>")
EOS_ID = total_tokens.index("<EOS>")


class FamilyHead(nn.Module):
    """klasse til at mappe et RNN hidden state til de tre familier"""
    def __init__(self, hidden_dim=128, n_classes=len(FAMILIES)):
        super().__init__()
        self.fc = nn.Linear(hidden_dim, n_classes)

    def forward(self, hidden):
        return self.fc(hidden)

def hidden_states(rnn_model, x, h_prev=None):
    """Funktion til at bruge modelen med frozen weights uden det lag hvor den forudsiger næste aminosyre"""
    emb = rnn_model.embedding(x)
    out, h_n = rnn_model.rnn(emb, h_prev)
    return out, h_n

@torch.no_grad()
def eval_head(rnn_model, head, loader, device, fractions=(0.1, 0.25, 0.5, 1.0)):
    """Accuracy af vores predictor efter at have set en given procentdel af hver sequence."""
    rnn_model.eval()
    head.eval()
    correct = {f: 0 for f in fractions}
    total = 0
    for x, x_shifted, y, length in loader:
        x, y, length = x.to(device), y.to(device), length.to(device)
        out, _ = hidden_states(rnn_model, x)
        logits = head(out)
        for f in fractions:
            idx = (length.float() * f).ceil().long().clamp(min=1)
            pred = logits[torch.arange(x.size(0), device=device), idx].argmax(-1)
            correct[f] += (pred == y).sum().item()
        total += x.size(0)
    return {f: correct[f] / total for f in fractions}


def train_head(rnn_model, train_loader, val_loader, device, n_epochs=10, lr=1e-3):
    head = FamilyHead(rnn_model.rnn.hidden_size).to(device)
    for p in rnn_model.parameters():
        p.requires_grad_(False)
    rnn_model.eval()
    opt = torch.optim.AdamW(head.parameters(), lr=lr)

    for epoch in range(n_epochs):
        head.train()
        run_loss, run_count = 0.0, 0
        for x, x_shifted, y, length in train_loader:
            x, x_shifted, y = x.to(device), x_shifted.to(device), y.to(device)
            with torch.no_grad():
                out, _ = hidden_states(rnn_model, x)
            logits = head(out)

            mask = x_shifted != IGNORE_INDEX
            target = y.unsqueeze(1).expand_as(mask)
            loss = F.cross_entropy(logits[mask], target[mask])
            opt.zero_grad()
            loss.backward()
            opt.step()
            run_loss += loss.item() * mask.sum().item()
            run_count += mask.sum().item()

        acc = eval_head(rnn_model, head, val_loader, device)
        acc_str = "  ".join(f"{int(f * 100)}%: {a:.3f}" for f, a in acc.items())
        print(f"epoch {epoch + 1:2d}  train loss {run_loss / run_count:.4f}  val acc  {acc_str}")
    return head


@torch.no_grad()
def generate(rnn_model, head, target_family, lam=1.0, max_len=127, device="cpu",
             temperature=1.0):
    """Sample en sequence med classifier guidance mod 'target_family'."""
    rnn_model.eval()
    head.eval()
    vocab_size = rnn_model.fc.out_features

    tok = torch.tensor([[BOS_ID]], device=device)
    h = None
    tokens = []
    for _ in range(max_len):
        out, h = hidden_states(rnn_model, tok, h)
        log_p = F.log_softmax(rnn_model.fc(out[:, -1]) / temperature, dim=-1)[0]

        if lam != 0.0:
            # p(y | x<i, x_i)
            cand = torch.arange(vocab_size, device=device).unsqueeze(1)
            h_rep = h.repeat(1, vocab_size, 1)
            out_c, _ = hidden_states(rnn_model, cand, h_rep)
            log_py = F.log_softmax(head(out_c[:, -1]), dim=-1)[:, target_family]
            log_p = log_p + lam * log_py

        log_p[PAD_ID] = -float("inf")
        log_p[BOS_ID] = -float("inf")
        nxt = torch.multinomial(log_p.softmax(-1), 1)
        if nxt.item() == EOS_ID:
            break
        tokens.append(nxt.item())
        tok = nxt.view(1, 1)

    return torch.tensor(tokens)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = ProteinDataset(ROOT / "data/train.csv")
    val_ds = ProteinDataset(ROOT / "data/val.csv")
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=256)

    rnn_model = ProteinRNN().to(device)
    rnn_model.load_state_dict(torch.load(WEIGHTS / "rnn.pt", map_location=device,
                                         weights_only=True))

    head = train_head(rnn_model, train_loader, val_loader, device)
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    torch.save(head.state_dict(), WEIGHTS / "family_head.pt")

    target = FAMILIES.index("HPr")
    print(f"\nguided generation towards {FAMILIES[target]}")
    for lam in (0.0, 0.5, 1.0, 2.0, 5.0):
        seqs = [generate(rnn_model, head, target, lam=lam, device=device) for _ in range(20)]
        hits, lengths = 0, []
        for s in seqs:
            lengths.append(len(s))
            if len(s) == 0:
                continue
            out, _ = hidden_states(rnn_model, torch.cat([torch.tensor([BOS_ID]), s]
                                                        ).unsqueeze(0).to(device))
            if head(out[:, -1]).argmax(-1).item() == target:
                hits += 1
        print(f"lambda {lam:4.1f}  target-family rate {hits / len(seqs):.2f}  "
              f"mean length {sum(lengths) / len(lengths):5.1f}  example {val_ds.decode(seqs[0])[:60]}")
