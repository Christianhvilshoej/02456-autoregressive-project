from pathlib import Path

import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence

from protgen.data.make_data import FAMILIES, total_tokens
from protgen.models.guided_sampling import sample_guided_gru
from protgen.models.gru import GRU
from protgen.models.gru_family_classifier import GRUClassifier
from protgen.models.sampling import BOS, PAD

if __name__ == "__main__":

    ROOT = Path(__file__).resolve().parents[3]
    RESULTS_DIR = ROOT / "results"
    device=torch.device("cpu")

    gru = GRU(hidden_size=128, hidden_layer=2).to(device)
    gru.load_state_dict(torch.load(RESULTS_DIR / "gru_best_final_27_nov.pt", map_location=device, weights_only=True))
    family_classifier = GRUClassifier( GRU(hidden_size=128, hidden_layer=2)).to(device)
    family_classifier.load_state_dict(torch.load(RESULTS_DIR / "pretrained_gru_classifier_best.pt", map_location=device, weights_only=True))
    family_classifier.eval()

    target_family = 1
    num_sequences = 100
    guidance_levels = [0.0, 0.5, 1.0, 2.0, 4.0]

    token_to_index = {
            token: index for index, token in enumerate(total_tokens)
        }

    rows = []

    for guidance_level in guidance_levels:
        torch.manual_seed(0)
        sequences = sample_guided_gru(
                model=gru,
                family_classifier=family_classifier,
                target_family=target_family,
                num_sequences=num_sequences,
                guidance_level=guidance_level,
                device=device,
            )
        
        sequence_tokens_tensor= [ torch.tensor( [BOS] + [token_to_index[amino_acid] for amino_acid in sequence], dtype=torch.long, device=device ) for sequence in sequences]
        sequence_tokens = pad_sequence( sequence_tokens_tensor, batch_first=True, padding_value=PAD ) # add padding to make sequences of the same length

        with torch.no_grad():
            family_probs = family_classifier(sequence_tokens).exp()

        for index, sequence in enumerate(sequences):
            predicted_family = family_probs[index].argmax(dim=0).item()
            target_family_probability = family_probs[index, target_family].item()
            
            rows.append({
                "setting": f"{FAMILIES[target_family]}_lambda_{guidance_level:g}",
                "guidance_level": guidance_level,
                "target_family": FAMILIES[target_family],
                "predicted_family": FAMILIES[predicted_family],
                "target_family_probability": target_family_probability,
                "target_hit": predicted_family == target_family,
                "length": len(sequence),
                "sequence": sequence,
            })

        print(f"Finished guidance_level={guidance_level}", flush=True)
    results = pd.DataFrame(rows)
    output_dir = RESULTS_DIR / "compare_lambda_for_guiding"
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / f"{FAMILIES[target_family]}_samples.csv", index=False)

    summary = results.groupby("guidance_level", as_index=False).agg(
        num_sequences=("target_hit", "size"),
        target_family_rate=("target_hit", "mean"),
        mean_target_family_probability=("target_family_probability", "mean"),
    )
    summary.to_csv(output_dir / f"{FAMILIES[target_family]}_summary.csv", index=False)

    print(summary.to_string(index=False))