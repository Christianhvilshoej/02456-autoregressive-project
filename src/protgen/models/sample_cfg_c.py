import csv
from pathlib import Path
import torch
import torch.nn.functional as F
from protgen.data import FAMILIES, ProteinDataset, total_tokens
from protgen.models.cfg_c import ConditionalProteinRNN
import pandas as pd

ROOT = Path(__file__).parents[3]
WEIGHTS = ROOT / "src/protgen/model_weights/cfg.pt"

PAD_ID = total_tokens.index("<PAD>")
BOS_ID = total_tokens.index("<BOS>")
EOS_ID = total_tokens.index("<EOS>")

@torch.no_grad()
def generate_cfg(model, target_family, w=0.0, max_len=127, device="cpu", temperature=1.0):
    #CFG guided gen of one protein sequence
    model.eval()

    tok = torch.tensor([[BOS_ID]], device=device)

    #target family and null family
    y_cond = torch.tensor([target_family], device=device)
    y_null = torch.full_like(y_cond, model.null_family_id)

    #seperat hidden states
    h_cond, h_null, tokens = None, None, []

    for _ in range(max_len):
        #predicts next token with and without family information
        logits_cond, h_cond = model(tok, y_cond, h_cond)
        logits_null, h_null = model(tok, y_null, h_null)
        #log probabilities
        log_p_cond = F.softmax(
            logits_cond[0, -1], dim=-1
        )
        log_p_null = F.softmax(
            logits_null[0, -1], dim=-1
        )
        #CFG
        log_p = (
            (1+w)*log_p_cond-w*log_p_null
        ) / temperature

        #do NOT generate padding or start tokens otherwise bad clanker
        log_p[PAD_ID] = -float("inf")
        log_p[BOS_ID] = -float("inf")

        #randomly sample next amino acid, could use argmax but multinomial 
        # allows for more diverse protein sequences
        nxt = torch.multinomial(log_p.softmax(-1), 1)

        #end by end of sequence
        if nxt.item() == EOS_ID:
            break

        tokens.append(nxt.item())
        tok = nxt.view(1, 1)

    return torch.tensor(tokens, dtype=torch.long)

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    #load the previously trained cfg model
    model = ConditionalProteinRNN().to(device)
    model.load_state_dict(
        torch.load(WEIGHTS, map_location=device, weights_only=True)
    )

    #loading validation dataset
    val_ds = ProteinDataset(ROOT / "data/val.csv")
    target = FAMILIES.index("HPr")
    rows, seqs = [], []

    #generate proteins with different guidance strengths
    for w in (0.0, 1.0, 2.0, 5.0):
        for _ in range(5):
            sequence = [
                generate_cfg(model, target, w=w, device=device)
            ]
            seqs.append(sequence)

        for seq in seqs:
            rows.append({
                "sequence": val_ds.decode(seq),
                "family": FAMILIES[target],
                "setting": f"w={w:g}"
            })

        print(
            f"w={w:g}  "
            f"mean length={sum(map(len, seqs)) / len(seqs):.1f}  "
            f"example={val_ds.decode(seqs[0])[:60]}"
        )

    #save seqs for eval
    output = ROOT / "results/sequences/cfg_HPr.csv"
    output.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(rows).to_csv(output, index=False)

    print(f"saved {len(rows)} sequences to {output}")