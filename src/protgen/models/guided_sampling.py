import torch
from torch.distributions import Categorical
from protgen.models.sampling import BOS, PAD, EOS, sequences_to_strings

from pathlib import Path

from protgen.models.gru import GRU
from protgen.models.gru_family_classifier import GRUClassifier
from protgen.data.make_data import FAMILIES, total_tokens

@torch.no_grad()
def sample_guided_gru(model, family_classifier, target_family, num_sequences, guidance_level=0.0, min_len=68, max_len=127, temperature=1.0, device="cpu"):
    model.eval()  # switch model to evaluation mode
    family_classifier.eval()
    tokens = torch.full(size=(num_sequences, 1), fill_value=BOS, dtype=torch.long, device=device) # first token bos

    vocab_size = model.output.out_features # how many tokens the model predicts ( are in vocabularly)
    all_possible_tokens = torch.arange(vocab_size, device=device) # create tensor with all protein tokens in vocab
    all_possible_tokens = all_possible_tokens.repeat(num_sequences).unsqueeze(1) # repeat for each sequence in the batch and add a new dimension
    
    for i in range(max_len):
        log_probs = model(tokens)  # call forward
        log_probs = log_probs[:, -1, :] #get next token pred
        log_probs = log_probs / temperature #divide per temp controll random in sampling

        if guidance_level > 0:

            prefixes_with_next_possible_token = tokens.repeat_interleave(repeats=vocab_size, dim=0) # repeat each prefix to later match them will all possible next tokens
            all_possible_sequences = torch.cat([prefixes_with_next_possible_token, all_possible_tokens], dim=1) # concatenate prefixes and candidate tokens to form full sequences

            num_possible_sequences, length_of_possible_sequences = all_possible_sequences.size()
            lengths_of_possible_sequences_tensor = torch.full( (num_possible_sequences,), length_of_possible_sequences, dtype=torch.long, device=device)
            family_log_probs = family_classifier( all_possible_sequences, lengths_of_possible_sequences_tensor) # outputs log probabilities for each family with shape (num_possible_sequences, 3)

            target_family_log_probs = family_log_probs[:, target_family]
            target_family_log_probs = target_family_log_probs.reshape(num_sequences, vocab_size)
            log_probs = log_probs + guidance_level * target_family_log_probs

        log_probs[:, [PAD, BOS]] = float("-inf") #prob bos or pad to be predicted is 0
        if i < min_len: #if less than minimum lenght do not output eos
            log_probs[:, EOS] = float("-inf")
        next_token = Categorical(logits=log_probs).sample()
        tokens = torch.cat([tokens, next_token.unsqueeze(1)], dim=1) #append next token ->unsqueeze(1) creates first a new dim
    return sequences_to_strings(tokens[:, 1:])


if __name__ == "__main__":

    ROOT = Path(__file__).resolve().parents[3]
    RESULTS_DIR = ROOT / "results"
    device=torch.device("cpu")

    gru = GRU(hidden_size=128, hidden_layer=2).to(device)
    gru.load_state_dict(torch.load(RESULTS_DIR / "gru_best_final_27_nov.pt", map_location=device, weights_only=True))
    family_classifier = GRUClassifier( GRU(hidden_size=128, hidden_layer=2)).to(device)
    family_classifier.load_state_dict(torch.load(RESULTS_DIR / "pretrained_gru_classifier_best.pt", map_location=device, weights_only=True))

    torch.manual_seed(0)

    target_family = 1

    sequences = sample_guided_gru(
        model=gru,
        family_classifier=family_classifier,
        target_family=target_family,
        num_sequences=4,
        guidance_level=1.0,
        device=device,
    )

    token_to_index = {
        token: index for index, token in enumerate(total_tokens)
    }

    with torch.no_grad():
        for sequence in sequences:
            
            sequence_tokens = [BOS] + [ token_to_index[amino_acid] for amino_acid in sequence ]
            sequence_tokens = torch.tensor( [sequence_tokens], dtype=torch.long, device=device)

            family_probs = family_classifier(sequence_tokens).exp()
            predicted_family = family_probs.argmax(dim=1).item()
            target_family_probability = family_probs[0, target_family].item()

            print(sequence)
            print(
                f"Predicted family: {FAMILIES[predicted_family]} | "
                f"{FAMILIES[target_family]} probability: {target_family_probability:.3f}"
            )
