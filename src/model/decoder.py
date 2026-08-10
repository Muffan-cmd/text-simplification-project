import torch
import torch.nn as nn
from src.model.attention import Attention
class Decoder(nn.Module):
    def __init__(self, vocab_size, embed_dim=256, hidden_dim=512, num_layers=1, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.attention = Attention(hidden_dim)
        self.lstm = nn.LSTM(
            embed_dim + hidden_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc_out = nn.Linear(hidden_dim * 2, vocab_size)

    def forward(self, input_token, hidden, cell, encoder_outputs, mask):
        embedded = self.embedding(input_token.unsqueeze(1))

        context, attn_weights = self.attention(hidden[-1], encoder_outputs, mask)

        lstm_input = torch.cat((embedded, context.unsqueeze(1)), dim=2)
        output, (hidden, cell) = self.lstm(lstm_input, (hidden, cell))

        output = output.squeeze(1)
        prediction = self.fc_out(torch.cat((output, context), dim=1))

        return prediction, hidden, cell, attn_weights