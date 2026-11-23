
import argparse
import json
import random
import re
from pathlib import Path

from datasets import load_dataset


def prepare_example(index, example):
    question = example["question"].strip()
    answer = example["answer"]

    if "####" not in answer:
        raise ValueError(f"Missing final answer in example {index}")

    reasoning, final_answer = answer.rsplit("####", 1)

    # Remove calculator annotations from the reference reasoning.
    reasoning = re.sub(r"<<[^<>]*>>", "", reasoning).strip()
    final_answer = final_answer.strip()

    if not question or not reasoning or not final_answer:
        raise ValueError(f"Incomplete example {index}")

    return {
        "source": "gsm8k_reference",
        "dataset_index": index,
        "question": question,
        "reasoning": reasoning,
        "final_answer": final_answer,
        "response": f"{reasoning}\nFinal answer: {final_answer}",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-samples", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        default="data/processed/gsm8k_reference_cot_pilot.jsonl",
    )
    args = parser.parse_args()

    if args.max_samples < 1:
        parser.error("--max-samples must be positive")

    print("Loading GSM8K training dataset...")
    dataset = load_dataset("openai/gsm8k", "main", split="train")

    sample_count = min(args.max_samples, len(dataset))
    indices = random.Random(args.seed).sample(
        range(len(dataset)), sample_count
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        for index in indices:
            prepared = prepare_example(index, dataset[index])
            file.write(json.dumps(prepared, ensure_ascii=False) + "\n")

    print(f"Prepared examples: {sample_count}")
    print(f"Saved to: {output_path}")
    print("Dataset split: train")


if __name__ == "__main__":
    main()
