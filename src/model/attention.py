import torch
import torch.nn as nn
import torch.nn.functional as F
class Attention(nn.Module):
    """
    Luong-style "general" attention: scores how relevant each encoder
    output is to the decoder's current hidden state, via a learned
    linear transformation.
    """
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, decoder_hidden, encoder_outputs, mask):
        energy = self.attn(encoder_outputs) 

        scores = torch.bmm(energy, decoder_hidden.unsqueeze(2)).squeeze(2)

        scores = scores.masked_fill(mask == 0, float("-inf"))

        attn_weights = F.softmax(scores, dim=1)  

        context = torch.bmm(attn_weights.unsqueeze(1), encoder_outputs).squeeze(1)

        return context, attn_weights