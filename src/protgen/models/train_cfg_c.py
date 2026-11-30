from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from protgen.data import ProteinDataset, IGNORE_INDEX
from protgen.models.cfg_c import (ConditionalProteinRNN, apply_label_dropout)

ROOT = Path(__file__).resolve().parents[3]   # models -> protgen -> src -> project root

@torch.no_grad()
def evaluate(model, loader, device, conditional=True):
    """Loss (nats/token), perplexity and top-1 accuracy over every real target token in loader.

    Sums over tokens rather than averaging per batch, so long and short sequences and a smaller
    last batch all count by the number of tokens they contain.
    """
    model.eval()
    total_loss, total_tokens = 0.0, 0

    for x, x_shifted, y, length in loader:
        x, x_shifted, y = x.to(device), x_shifted.to(device), y.to(device)

        #If wanted to evaluate without the family information if requested
        if not conditional:
            y = torch.full_like(y, model.null_family_id)

        logits, _ = model(x, y)

        total_loss += F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), 
            x_shifted.reshape(-1), 
            ignore_index=IGNORE_INDEX, 
            reduction="sum"
        ).item()

        total_tokens += (x_shifted != IGNORE_INDEX).sum().item()

    return total_loss / total_tokens

def train():
    train_ds = ProteinDataset(ROOT / "data/train.csv")
    val_ds = ProteinDataset(ROOT / "data/val.csv")
    
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=256)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"using device: {device}")

    model = ConditionalProteinRNN(
        vocab_size=train_ds.vocab_size, 
        num_families=len(train_ds.fam_to_idx)).to(device)
    print(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    n_epochs = 10

    for epoch in range(n_epochs):
        model.train()
        train_loss, train_count = 0.0, 0
        for x, x_shifted, y, length in train_loader:
            x, x_shifted, y = x.to(device), x_shifted.to(device), y.to(device)

            y_dropped = apply_label_dropout(
                y, 
                null_family_id=model.null_family_id,
                p_drop=0.15
            )

            logits, _ = model(x, y_dropped)

            loss = F.cross_entropy(
                logits.reshape(-1, 23), 
                x_shifted.reshape(-1), 
                ignore_index=IGNORE_INDEX
            )

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 
                1.0
            )
            opt.step()

            # loss is a per-token mean, so weight it by the batch's token count for an epoch average
            n_tokens = (x_shifted != IGNORE_INDEX).sum().item()
            train_loss += loss.item() * n_tokens
            train_count += n_tokens

        val_cond = evaluate(model, val_loader, device, conditional=True)

        val_uncond = evaluate(model, val_loader, device, conditional=False)

        print(
            f"epoch {epoch + 1:2d}  train {train_loss / train_count:.4f}  "
            f"val conditional {val_cond:.4f}   "
            f"val unconditional {val_uncond:.4f}"
        )

    save_dir = ROOT / "src/protgen/model_weights"
    save_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_dir / "cfg.pt")

if __name__ == "__main__":
    train()