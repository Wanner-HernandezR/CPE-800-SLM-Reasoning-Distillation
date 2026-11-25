import json
import os
import re

import torch
import yaml
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


CONFIG_PATH = "configs/qwen2.5_0.5b.yaml"


def load_config():
    """Load experiment settings from the YAML configuration file."""
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)

def extract_gold_answer(answer):
    """Extract the final numerical answer from a GSM8K solution."""
    if "####" not in answer:
        return None

    return answer.split("####")[-1].strip().replace(",", "")


def extract_model_answer(response):
    """Extract the final answer from the model's response."""

    final_match = re.search(
        r"FINAL_ANSWER:\s*\$?(-?\d+(?:,\d{3})*(?:\.\d+)?)",
        response,
        re.IGNORECASE,
    )

    if final_match:
        return final_match.group(1).replace(",", "")

    # Prefer an explicit boxed final answer over unrelated numbers.
    boxed_answers = re.findall(
        r"\\boxed\s*\{\s*\$?(-?\d+(?:,\d{3})*(?:\.\d+)?)\s*\}",
        response,
    )

    if boxed_answers:
        return boxed_answers[-1].replace(",", "")

    # Fallback for responses that do not follow the requested format
    numbers = re.findall(
        r"-?\d+(?:,\d{3})*(?:\.\d+)?",
        response,
    )

    if not numbers:
        return None

    return numbers[-1].replace(",", "")

def main():
    config = load_config()

    model_name = config["model"]["name"]
    dataset_name = config["dataset"]["name"]
    dataset_config = config["dataset"]["config"]
    split = config["dataset"]["split"]
    max_samples = config["evaluation"]["max_samples"]
    max_new_tokens = config["generation"]["max_new_tokens"]

    print(f"Loading model: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype="auto",
        device_map="auto",
    )

    model.eval()

    print(f"Model loaded on: {model.device}")
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    print(f"Loading dataset: {dataset_name}")

    dataset = load_dataset(
        dataset_name,
        dataset_config,
        split=split,
    )

    dataset = dataset.select(
        range(min(max_samples, len(dataset)))
    )

    print(f"Loaded {len(dataset)} GSM8K questions.")

    checkpoint_path = os.path.join(
        config["output"]["directory"],
        "qwen2.5_0.5b_gsm8k_checkpoint.json",
    )

    results = []
    correct = 0
    start_index = 0

    # Resume from an existing checkpoint if one exists
    if os.path.exists(checkpoint_path):
        print(f"Checkpoint found: {checkpoint_path}")

        with open(checkpoint_path, "r", encoding="utf-8") as file:
            results = json.load(file)

        start_index = len(results)
        correct = sum(
            1 for result in results if result["correct"]
        )

        print(f"Resuming from question {start_index + 1}")
        print(f"Previous results loaded: {start_index}")
        print(f"Previous correct answers: {correct}")

    print("\nStarting baseline evaluation...")

    for index in tqdm(
        range(start_index, len(dataset)),
        initial=start_index,
        total=len(dataset),
    ):
        example = dataset[index]
        question = example["question"]
        gold_answer = extract_gold_answer(example["answer"])

        messages = [
            {
                "role": "system",
                "content": (
                    "Solve the math problem step by step. "
                    "At the end, give only the final numerical answer "
                    "in the format FINAL_ANSWER: <number>."
                ),
            },
            {
                "role": "user",
                "content": question,
            },
        ]

        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = tokenizer(
            text,
            return_tensors="pt",
        ).to(model.device)

        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        generated_tokens = output[
            0, inputs["input_ids"].shape[1]:
        ]

        response = tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True,
        )

        predicted_answer = extract_model_answer(response)

        is_correct = predicted_answer == gold_answer

        if is_correct:
            correct += 1

        results.append(
            {
                "id": index,
                "question": question,
                "gold_answer": gold_answer,
                "predicted_answer": predicted_answer,
                "correct": is_correct,
                "response": response,
            }
        )

        # Save a checkpoint every 25 questions
        if (index + 1) % 25 == 0:
            os.makedirs(
                config["output"]["directory"],
                exist_ok=True,
            )

            checkpoint_path = os.path.join(
                config["output"]["directory"],
                "qwen2.5_0.5b_gsm8k_checkpoint.json",
            )

            with open(checkpoint_path, "w", encoding="utf-8") as file:
                json.dump(results, file, indent=2)

            checkpoint_accuracy = correct / len(results)

            print(
                f"\nCheckpoint: {index + 1}/{len(dataset)} | "
                f"Accuracy so far: {checkpoint_accuracy:.2%}"
            )

        accuracy = correct / len(results)

    os.makedirs(
        config["output"]["directory"],
        exist_ok=True,
    )

    output_path = os.path.join(
        config["output"]["directory"],
        "qwen2.5_0.5b_gsm8k_base.json",
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    print("\nBaseline Evaluation Complete")
    print("----------------------------")
    print(f"Model: {model_name}")
    print("Dataset: GSM8K")
    print(f"Samples: {len(results)}")
    print(f"Correct: {correct}")
    print(f"Accuracy: {accuracy:.2%}")
    print(f"Results saved to: {output_path}")

if __name__ == "__main__":
    main()