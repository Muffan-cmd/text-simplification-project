import torch

from src.preprocess import load_tokenizer, encode, decode, PAD_ID, SOS_ID, EOS_ID
from src.model.encoder import Encoder
from src.model.decoder import Decoder

def load_trained_model(checkpoint_path, vocab_size, embed_dim=128, hidden_dim=256, device="cpu"):
    encoder = Encoder(vocab_size, embed_dim, hidden_dim)
    decoder = Decoder(vocab_size, embed_dim, hidden_dim)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    encoder_state = {k.replace("encoder.", ""): v for k, v in checkpoint.items() if k.startswith("encoder.")}
    decoder_state = {k.replace("decoder.", ""): v for k, v in checkpoint.items() if k.startswith("decoder.")}
    encoder.load_state_dict(encoder_state)
    decoder.load_state_dict(decoder_state)

    encoder.eval()
    decoder.eval()
    return encoder, decoder

def simplify_sentence(sentence, sp, encoder, decoder, device="cpu", max_len=50):
    src_ids = torch.tensor(encode(sp, sentence)).unsqueeze(0).to(device)
    src_lengths = torch.tensor([src_ids.size(1)])

    with torch.no_grad():
        encoder_outputs, (hidden, cell) = encoder(src_ids, src_lengths)
        mask = (src_ids != PAD_ID).long()

        input_token = torch.tensor([SOS_ID], device=device)
        output_ids = []

        for _ in range(max_len):
            prediction, hidden, cell, _ = decoder(input_token, hidden, cell, encoder_outputs, mask)
            top1 = prediction.argmax(1)
            token_id = top1.item()

            if token_id == EOS_ID:
                break

            output_ids.append(token_id)
            input_token = top1

    return decode(sp, output_ids)




if __name__ == "__main__":
    device = "cpu"
    sp = load_tokenizer()
    vocab_size = sp.get_piece_size()

    encoder, decoder = load_trained_model("checkpoints/model.pt", vocab_size, device=device)

    test_sentence = "Adjacent counties are Marin and Mendocino."
    result = simplify_sentence(test_sentence, sp, encoder, decoder, device=device)

    print(f"Original: {test_sentence}")
    print(f"Simplified: {result}")