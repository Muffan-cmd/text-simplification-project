import torch
from src.model.encoder import Encoder
from src.model.decoder import Decoder
from src.preprocess import load_tokenizer, encode, PAD_ID, SOS_ID

sp = load_tokenizer()
vocab_size = sp.get_piece_size()

encoder = Encoder(vocab_size=vocab_size, embed_dim=256, hidden_dim=512)
decoder = Decoder(vocab_size=vocab_size, embed_dim=256, hidden_dim=512)

sentences = [
    "Adjacent counties are Marin and Mendocino.",
    "The cat sat on the mat.",
]
token_ids = [torch.tensor(encode(sp, s)) for s in sentences]
lengths = torch.tensor([len(t) for t in token_ids])
src = torch.nn.utils.rnn.pad_sequence(token_ids, batch_first=True, padding_value=PAD_ID)

mask = (src != PAD_ID).long()

encoder_outputs, (hidden, cell) = encoder(src, lengths)

decoder_input = torch.tensor([SOS_ID, SOS_ID])
prediction, hidden, cell, attn_weights = decoder(decoder_input, hidden, cell, encoder_outputs, mask)

print("Encoder outputs shape:", encoder_outputs.shape)
print("Decoder prediction shape:", prediction.shape)
print("Attention weights shape:", attn_weights.shape)
print("Predicted token IDs (argmax):", prediction.argmax(dim=1))