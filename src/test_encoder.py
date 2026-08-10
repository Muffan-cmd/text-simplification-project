import torch
from src.model.encoder import Encoder
from src.preprocess import load_tokenizer, encode

sp = load_tokenizer()
vocab_size = sp.get_piece_size()

encoder = Encoder(vocab_size=vocab_size, embed_dim=256, hidden_dim=512)

sentences = [
    "Adjacent counties are Marin and Mendocino.",
    "The cat sat on the mat.",
]
token_ids = [torch.tensor(encode(sp, s)) for s in sentences]

lengths = torch.tensor([len(t) for t in token_ids])
padded = torch.nn.utils.rnn.pad_sequence(token_ids, batch_first=True, padding_value=0)

outputs, (hidden, cell) = encoder(padded, lengths)

print("Input shape:", padded.shape)
print("Encoder outputs shape:", outputs.shape)
print("Hidden state shape:", hidden.shape)
print("Cell state shape:", cell.shape)