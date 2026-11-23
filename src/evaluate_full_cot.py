
import argparse
import json
from pathlib import Path

import torch
from datasets import load_dataset
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from evaluate_base import extract_gold_answer, extract_model_answer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
    )
    parser.add_argument(
        "--adapter",
        default="checkpoints/gsm8k_reference_cot_12step",
    )
    parser.add_argument(
        "--baseline",
        default="results/qwen2.5_0.5b_gsm8k_base.json",
    )
    parser.add_argument("--max-samples", type=int, default=10)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument(
        "--output",
        default="results/gsm8k_reference_cot_12step_pilot.json",
    )
    args = parser.parse_args()

    if args.max_samples < 1:
        parser.error("--max-samples must be positive")

    if not Path(args.adapter, "adapter_config.json").exists():
        raise FileNotFoundError("LoRA adapter not found.")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available.")

    print("Loading original baseline results...")
    with open(args.baseline, encoding="utf-8") as file:
        baseline_results = json.load(file)

    baseline_by_id = {
        record["id"]: record for record in baseline_results
    }

    print("Loading GSM8K test dataset...")
    dataset = load_dataset(
        "openai/gsm8k", "main", split="test"
    )
    sample_count = min(args.max_samples, len(dataset))

    print("Loading tokenizer and student model...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype="auto",
        device_map="auto",
    )

    print("Loading LoRA adapter...")
    model = PeftModel.from_pretrained(
        base_model, args.adapter
    )
    model.eval()

    results = []
    base_correct = 0
    adapter_correct = 0

    for index in tqdm(range(sample_count)):
        example = dataset[index]
        question = example["question"]
        gold_answer = extract_gold_answer(example["answer"])

        baseline = baseline_by_id.get(index)
        if baseline is None:
            raise ValueError(
                f"Missing baseline result for question {index}"
            )

        if baseline["question"] != question:
            raise ValueError(
                f"Question mismatch at index {index}"
            )

        # Re-score the saved baseline response with the
        # same parser used for the adapted model.
        baseline_answer = extract_model_answer(
            baseline["response"]
        )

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

        # Match the original baseline evaluation prompt.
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
            output = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
            )

        generated = output[
            0, inputs["input_ids"].shape[1]:
        ]

        response = tokenizer.decode(
            generated,
            skip_special_tokens=True,
        )

        adapter_answer = extract_model_answer(response)

        base_ok = baseline_answer == gold_answer
        adapter_ok = adapter_answer == gold_answer

        base_correct += int(base_ok)
        adapter_correct += int(adapter_ok)

        results.append({
            "id": index,
            "question": question,
            "gold_answer": gold_answer,
            "baseline_answer": baseline_answer,
            "adapter_answer": adapter_answer,
            "baseline_correct": base_ok,
            "adapter_correct": adapter_ok,
            "baseline_response": baseline["response"],
            "adapter_response": response,
        })

    summary = {
        "experiment": "gsm8k_reference_cot_12step_pilot",
        "samples": sample_count,
        "baseline_correct": base_correct,
        "adapter_correct": adapter_correct,
        "baseline_accuracy": base_correct / sample_count,
        "adapter_accuracy": adapter_correct / sample_count,
        "scoring": "evaluate_base.extract_model_answer",
        "results": results,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("\nEvaluation Complete")
    print("-------------------")
    print(f"Questions: {sample_count}")
    print(
        f"Original student: "
        f"{base_correct}/{sample_count} "
        f"({base_correct / sample_count:.2%})"
    )
    print(
        f"LoRA student: "
        f"{adapter_correct}/{sample_count} "
        f"({adapter_correct / sample_count:.2%})"
    )
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
