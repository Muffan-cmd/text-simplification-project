import os
import json
import time
import argparse
from dotenv import load_dotenv
from google import genai
from src.data import load_asset

load_dotenv()

MODEL_NAME = "gemini-3.1-flash-lite"

FEW_SHOT_EXAMPLES = [
    {
        "original": "The cat, which had been sitting on the windowsill for hours, suddenly leaped down.",
        "simple": "The cat sat on the windowsill for hours. Then it suddenly jumped down."
    },
    {
        "original": "Despite the inclement weather, the event proceeded as originally scheduled.",
        "simple": "The weather was bad, but the event happened as planned."
    },
    {
        "original": "The committee's decision, which was met with considerable controversy, was ultimately reversed.",
        "simple": "The committee made a decision. Many people disagreed with it. Later, the committee changed its mind."
    },
]


def build_zero_shot_prompt(sentence, variant="v1"):
    if variant == "v1":
        return f"Simplify the following sentence so it is easier to read. Only output the simplified sentence, nothing else.\n\nSentence: {sentence}"
    else:
        return f"Rewrite this sentence using simpler words and shorter structure, while keeping the same meaning. Respond with only the rewritten sentence.\n\nOriginal: {sentence}\nSimplified:"


def build_few_shot_prompt(sentence, variant="v1"):
    examples_text = "\n\n".join(
        f"Original: {ex['original']}\nSimplified: {ex['simple']}" for ex in FEW_SHOT_EXAMPLES
    )
    if variant == "v1":
        return f"Here are examples of simplifying sentences:\n\n{examples_text}\n\nNow simplify this sentence the same way. Only output the simplified sentence.\n\nOriginal: {sentence}\nSimplified:"
    else:
        return f"You are simplifying text for easier reading. Follow the pattern in these examples:\n\n{examples_text}\n\nSentence to simplify: {sentence}\nYour simplified version:"


def run_baseline(client, test_sentences, setting, variant, limit=None):
    results = []
    sentences = test_sentences[:limit] if limit else test_sentences

    for i, sentence in enumerate(sentences):
        if setting == "zero_shot":
            prompt = build_zero_shot_prompt(sentence, variant)
        else:
            prompt = build_few_shot_prompt(sentence, variant)

        response = client.models.generate_content(model=MODEL_NAME, contents=prompt)
        output = response.text.strip()

        results.append({
            "index": i,
            "original": sentence,
            "output": output,
        })

        if (i + 1) % 25 == 0:
            print(f"  {setting}/{variant}: {i + 1}/{len(sentences)} done")

        time.sleep(4)

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None,
                         help="Limit number of test sentences (for quick testing)")
    args = parser.parse_args()

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found. Check your .env file.")

    client = genai.Client(api_key=api_key)

    asset = load_asset()
    test_sentences = [row["original"] for row in asset["test"]]
    print(f"Loaded {len(test_sentences)} test sentences from ASSET.")
    if args.limit:
        print(f"Limiting to first {args.limit} sentences for this run.")

    os.makedirs("results", exist_ok=True)

    all_results = {}
    for setting in ["zero_shot", "few_shot"]:
        for variant in ["v1", "v2"]:
            key = f"{setting}_{variant}"
            print(f"Running {key}...")
            all_results[key] = run_baseline(client, test_sentences, setting, variant, args.limit)

    with open("results/llm_baseline_outputs.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print("\nSaved all outputs to results/llm_baseline_outputs.json")


if __name__ == "__main__":
    main()