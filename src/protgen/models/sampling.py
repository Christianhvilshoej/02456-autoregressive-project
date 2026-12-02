import torch
from torch.distributions import Categorical
import torch.nn.functional as F
from protgen.data.make_data import total_tokens

PAD, BOS, EOS = 0, 1, 2


@torch.no_grad()  # turn off gradient tracking as we are not training
def sample( model, num_sequences, min_len = 68, max_len=127, temperature=1.0, device="cpu"):
    model.eval()  # switch model to evaluation mode
    context_size = model.context_size # the number of previous tokens the model sees
    previous_tokens=torch.zeros(num_sequences, context_size, dtype=torch.long, device=device) # initialize placeholder for previous tokens
    previous_tokens[:, -1] = BOS 


    sequences = torch.zeros(num_sequences, max_len, dtype=torch.long, device=device) # initialize placeholder for generated sequences

    for i in range(max_len):
        logits = model(previous_tokens)/temperature # raw scores per tokens, per sequence
        logits[:, [PAD, BOS]] = float("-inf") # prevent the model from generating PAD and BOS tokens

        if i < min_len:
            logits[:, EOS] = float("-inf") # prevent generating EOS before minimum length is achieved
        next_token=Categorical(logits=logits).sample() # select new token based on logits
        sequences[:, i] = next_token 
        previous_tokens[:, :-1] = previous_tokens[:, 1:]
        previous_tokens[:, -1] = next_token
    return sequences

def sequences_to_strings(tokens):
    strings = []
    for row in tokens.cpu().tolist():
        if EOS in row:
            row = row[:row.index(EOS)] # drop everything from the first EOS on
        strings.append("".join(total_tokens[token] for token in row))
    return strings

@torch.no_grad()
def sample_gru(model, num_sequences, min_len=68, max_len=127, temperature=1.0, device="cpu"):
    model.eval()  # switch model to evaluation mode
    tokens = torch.full( # first token bos
        (num_sequences, 1),
        BOS,
        dtype=torch.long,
        device=device
    )
    for i in range(max_len):
        log_probs = model(tokens)  # call forward
        log_probs = log_probs[:, -1, :] #get next token pred
        log_probs = log_probs / temperature #divide per temp controll random in sampling
        log_probs[:, [PAD, BOS]] = float("-inf") #prob bos or pad to be predicted is 0
        if i < min_len: #if less than minimum lenght do not output eos
            log_probs[:, EOS] = float("-inf")
        next_token = Categorical(logits=log_probs).sample()
        tokens = torch.cat([tokens, next_token.unsqueeze(1)], dim=1) #append next token ->unsqueeze(1) creates first a new dim
    return sequences_to_strings(tokens[:, 1:])

@torch.no_grad()
def sample_gru_free_guidance(model,  num_sequences, target_family, w= 1.0, min_len=68, max_len=127, temperature=1.0, device="cpu"):
    model.eval()  # switch model to evaluation mode
    tokens = torch.full( # first token bos
        (num_sequences, 1),
        BOS,
        dtype=torch.long,
        device=device
    )
    family_label = torch.full(
        (num_sequences,),
        target_family,
        dtype=torch.long,
        device=device
    )
    null = torch.full(
        (num_sequences,),
        3,
        dtype=torch.long,
        device=device
    )
    for i in range(max_len):
        with_family_label = model(tokens, family_label)
        without_family_label = model(tokens, null)
        with_family_label = with_family_label[:, -1, :] #get next token pred
        without_family_label = without_family_label[:, -1, :] #get next token pred
        log_probs = (1 + w) * with_family_label - w * without_family_label
        log_probs = log_probs / temperature #divide per temp controll random in sampling
        log_probs[:, [PAD, BOS]] = float("-inf") #prob bos or pad to be predicted is 0
        if i < min_len: #if less than minimum lenght do not output eos
            log_probs[:, EOS] = float("-inf")
        next_token = Categorical(logits=log_probs).sample()
        tokens = torch.cat([tokens, next_token.unsqueeze(1)], dim=1) #append next token ->unsqueeze(1) creates first a new dim
    return sequences_to_strings(tokens[:, 1:])
