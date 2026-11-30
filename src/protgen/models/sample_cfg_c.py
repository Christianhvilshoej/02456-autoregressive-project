import csv
from pathlib import Path

import torch
import torch.nn.functional as F

from protgen.data import FAMILIES, ProteinDataset, total_tokens
from protgen.models.cfg_c import ConditionalProteinRNN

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