
import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from evaluate_base import extract_model_answer


def load_validation_data(path, max_samples):
    records = []

    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    return records[:max_samples]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
    )
    parser.add_argument(
        "--data",
        default="data/processed/gsm8k_reference_cot_validation.jsonl",
    )
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument(
        "--output",
        default="results/gsm8k_validation.json",
    )

    args = parser.parse_args()

    if args.max_samples < 1:
        parser.error("--max-samples must be positive")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available.")

    records = load_validation_data(
        args.data, args.max_samples
    )

    if not records:
        raise ValueError("Validation dataset is empty.")

    print(f"Validation examples: {len(records)}")
    print("Loading tokenizer and student model...")

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype="auto",
        device_map="auto",
    )

    if args.adapter:
        if not Path(args.adapter, "adapter_config.json").exists():
            raise FileNotFoundError(
                f"Adapter not found: {args.adapter}"
            )

        print(f"Loading LoRA adapter: {args.adapter}")
        model = PeftModel.from_pretrained(
            model, args.adapter
        )

    model.eval()

    results = []
    correct = 0

    print("Starting validation...")

    for record in tqdm(records):
        question = record["question"]
        gold_answer = record["final_answer"].replace(",", "")

        messages = [
            {
                "role": "system",
                "content": (
                    "Solve the math problem step by step. "
                    "At the end, give only the final numerical "
                    "answer in the format FINAL_ANSWER: <number>."
                ),
            },
            {
                "role": "user",
                "content": question,
            },
        ]

        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
        ).to(model.device)

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        generated = outputs[
            0, inputs["input_ids"].shape[1]:
        ]

        response = tokenizer.decode(
            generated,
            skip_special_tokens=True,
        )

        predicted_answer = extract_model_answer(response)
        is_correct = predicted_answer == gold_answer

        if is_correct:
            correct += 1

        results.append({
            "dataset_index": record["dataset_index"],
            "question": question,
            "gold_answer": gold_answer,
            "predicted_answer": predicted_answer,
            "correct": is_correct,
            "response": response,
        })

    accuracy = correct / len(results)

    summary = {
        "model": args.model,
        "adapter": args.adapter,
        "dataset": args.data,
        "sample_count": len(results),
        "correct": correct,
        "accuracy": accuracy,
        "scoring": "evaluate_base.extract_model_answer",
        "results": results,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("\nValidation Complete")
    print("-------------------")
    print(f"Examples: {len(results)}")
    print(f"Correct: {correct}")
    print(f"Accuracy: {accuracy:.2%}")
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
