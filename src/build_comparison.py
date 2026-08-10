import json
from src.data import load_asset

def main():
    asset = load_asset()
    test_data = asset["test"].select(range(100))

    with open("results/lstm_outputs.json", "r", encoding="utf-8") as f:
        lstm_data = json.load(f)

    with open("results/llm_baseline_outputs.json", "r", encoding="utf-8") as f:
        llm_data = json.load(f)
    llm_outputs = llm_data["few_shot_v1"]  # highest-scoring setting, used as "the LLM" for the table

    combined = []
    for i, row in enumerate(test_data):
        combined.append({
            "index": i,
            "source": row["original"],
            "references": row["simplifications"][:3],  # just show first 3 of 10 for readability
            "lstm_output": lstm_data[i]["output"],
            "llm_output": llm_outputs[i]["output"],
        })

    with open("results/qualitative_comparison.json", "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(combined)} combined examples to results/qualitative_comparison.json")


if __name__ == "__main__":
    main()