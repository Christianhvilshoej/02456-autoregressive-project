import torch
import torch.nn as nn

class ConditionalProteinRNN(nn.Module):
    def __init__(self, vocab_size = 23, embed_dim = 32, hidden_dim=128, layers = 1, num_families=3):
        super().__init__()

        self.null_family_id = num_families

        self.embedding = nn.Embedding(vocab_size, embed_dim)

        self.family_embedding = nn.Embedding(4, embed_dim)

        self.rnn = nn.RNN(input_size = embed_dim,
                          hidden_size = hidden_dim,
                          num_layers = layers,
                          batch_first = True)

        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, y, h_prev=None):

        x_embed = self.embedding(x)

        y_embed = self.family_embedding(y).unsqueeze(1)

        x_conditioned = x_embed + y_embed

        rnn_out, h_n = self.rnn(x_conditioned,h_prev)

        logits = self.fc(rnn_out)

        return logits, h_n

def apply_label_dropout(y, null_family_id=3, p_drop=0.2):

    mask = torch.rand(y.shape, device=y.device) < p_drop # to randomly select which protein lable to replace

    y_dropped = y.clone()

    y_dropped[mask] = null_family_id #replace selected labels with the null label

    return y_dropped