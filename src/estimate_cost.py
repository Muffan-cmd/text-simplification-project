import json

INPUT_PRICE_PER_M = 0.25
OUTPUT_PRICE_PER_M = 1.50

FEW_SHOT_OVERHEAD_WORDS = 90  

def estimate_tokens(text):
    return int(len(text.split()) * 1.3)  


def main():
    with open("results/llm_baseline_outputs.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    total_input_tokens = 0
    total_output_tokens = 0

    for key, results in data.items():
        is_few_shot = key.startswith("few_shot")
        for r in results:
            total_input_tokens += estimate_tokens(r["original"]) + (
                int(FEW_SHOT_OVERHEAD_WORDS * 1.3) if is_few_shot else 0
            )
            total_output_tokens += estimate_tokens(r["output"])

    input_cost = (total_input_tokens / 1_000_000) * INPUT_PRICE_PER_M
    output_cost = (total_output_tokens / 1_000_000) * OUTPUT_PRICE_PER_M
    total_cost = input_cost + output_cost

    print(f"Total requests: {sum(len(v) for v in data.values())}")
    print(f"Estimated input tokens: {total_input_tokens:,}")
    print(f"Estimated output tokens: {total_output_tokens:,}")
    print(f"Estimated paid-tier cost: ${total_cost:.4f}")
    print(f"  (Input: ${input_cost:.4f}, Output: ${output_cost:.4f})")
    print(f"Actual cost incurred (free tier): $0.00")


if __name__ == "__main__":
    main()