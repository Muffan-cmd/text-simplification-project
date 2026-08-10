import json
import torch

from src.data import load_asset
from src.preprocess import load_tokenizer
from src.inference import load_trained_model, simplify_sentence

def main():
    device = "cpu"
    sp = load_tokenizer()
    vocab_size = sp.get_piece_size()

    encoder, decoder = load_trained_model("checkpoints/model.pt", vocab_size, device=device)

    asset = load_asset()
    test_sentences = [row["original"] for row in asset["test"]][:100]  # matches LLM baseline subset

    results = []
    for i, sentence in enumerate(test_sentences):
        output = simplify_sentence(sentence, sp, encoder, decoder, device=device)
        results.append({"index": i, "original": sentence, "output": output})

        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(test_sentences)} done")

    with open("results/lstm_outputs.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("Saved to results/lstm_outputs.json")


if __name__ == "__main__":
    main()