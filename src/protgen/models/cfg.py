import torch
import torch.nn as nn

class ConditionalProteinRNN(nn.Module):
    def __init__(self, vocab_size = 23, embed_dim = 32, hidden_dim=128, layers = 1, num_families=3):
        super.__init__()

        self.null_family_id = num_families

        self.embedding = nn.Embedding(vocab_size, embed_dim)

        self.family_embedding = nn.Embedding(4, embed_dim)

        self.rnn = nn.RNN(input_size = embed_dim,
                          hidden_size = hidden_dim,
                          num_layers = layers,
                          batch_first = True)

        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, h_prev=None):
        
        x = self.embedding(x)
        
        rnn_out, h_n = self.rnn(x,h_prev)
        
        last_output = rnn_out[:, -1, :]
        
        logits = self.fc(rnn_out)
        
        return logits, h_n