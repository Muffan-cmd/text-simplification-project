import json
from easse.sari import corpus_sari
from src.data import load_asset

def main():
    asset = load_asset()
    test_data = asset["test"].select(range(100))

    orig_sents = [row["original"] for row in test_data]
    refs = list(zip(*[row["simplifications"] for row in test_data]))
    refs_sents = [list(r) for r in refs]

    with open("results/lstm_outputs.json", "r", encoding="utf-8") as f:
        lstm_data = json.load(f)
    lstm_sys = [r["output"] for r in lstm_data]

    with open("results/llm_baseline_outputs.json", "r", encoding="utf-8") as f:
        llm_data = json.load(f)

    print("SARI scores (higher is better, 0-100 scale)\n")

    lstm_score = corpus_sari(orig_sents=orig_sents, sys_sents=lstm_sys, refs_sents=refs_sents)
    print(f"LSTM:              {lstm_score:.2f}")

    for setting, results in llm_data.items():
        llm_sys = [r["output"] for r in results]
        score = corpus_sari(orig_sents=orig_sents, sys_sents=llm_sys, refs_sents=refs_sents)
        print(f"LLM ({setting}):  {score:.2f}")


if __name__ == "__main__":
    main()