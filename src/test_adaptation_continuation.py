
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from score_reasoning_steps import (
    SYSTEM_PROMPT,
    calculate_step_nll,
)


MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
NLL_FILE = "results/gsm8k_reference_step_nll_train256.json"
REWRITE_FILE = "results/adaptation_rewrite_355_pilot.json"
OUTPUT_FILE = "results/adaptation_continuation_355_pilot.json"

QUESTION_ID = 355
STEP_INDEX = 5
MAX_LENGTH = 512


def load_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def tokenize(tokenizer, text):
    return tokenizer(
        text,
        add_special_tokens=False,
    )["input_ids"]


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available.")

    nll_data = load_json(NLL_FILE)
    rewrite_data = load_json(REWRITE_FILE)

    problem = next(
        p for p in nll_data["results"]
        if p["dataset_index"] == QUESTION_ID
    )

    steps = problem["steps"]

    current = next(
        s for s in steps
        if s["step_index"] == STEP_INDEX
    )

    following = next(
        s for s in steps
        if s["step_index"] == STEP_INDEX + 1
    )

    print("Loading original student model...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        dtype="auto",
    ).to("cuda")

    model.eval()

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": problem["question"]},
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    context_ids = tokenize(tokenizer, prompt)

    for step in steps:
        if step["step_index"] >= STEP_INDEX:
            break

        context_ids.extend(
            tokenize(tokenizer, step["text"] + "\n")
        )

    next_ids = tokenize(
        tokenizer,
        following["text"] + "\n",
    )

    results = []

    for alternative in rewrite_data["results"]:
        name = alternative["version"]
        text = alternative["text"]

        if name == "original" and text != current["text"]:
            raise ValueError("Original reasoning mismatch.")

        current_ids = tokenize(
            tokenizer,
            text + "\n",
        )

        next_context = context_ids + current_ids

        if len(next_context) + len(next_ids) > MAX_LENGTH:
            print(f"Skipping {name}: too long")
            continue

        current_nll = calculate_step_nll(
            model,
            context_ids,
            current_ids,
        )

        continuation_nll = calculate_step_nll(
            model,
            next_context,
            next_ids,
        )

        total_tokens = len(current_ids) + len(next_ids)

        combined_nll = (
            current_nll * len(current_ids)
            + continuation_nll * len(next_ids)
        ) / total_tokens

        results.append({
            "version": name,
            "current_step_nll": current_nll,
            "next_step_nll": continuation_nll,
            "combined_nll": combined_nll,
            "current_tokens": len(current_ids),
            "next_tokens": len(next_ids),
        })

        print(f"\nVersion: {name}")
        print(f"Step 5 NLL: {current_nll:.4f}")
        print(f"Step 6 NLL: {continuation_nll:.4f}")
        print(f"Combined NLL: {combined_nll:.4f}")

    baseline = next(
        r for r in results
        if r["version"] == "original"
    )

    for result in results:
        result["delta_next_nll"] = (
            result["next_step_nll"]
            - baseline["next_step_nll"]
        )

        result["delta_combined_nll"] = (
            result["combined_nll"]
            - baseline["combined_nll"]
        )

    output = {
        "experiment": "adaptation_continuation_pilot",
        "model": MODEL,
        "question_id": QUESTION_ID,
        "adapted_step": STEP_INDEX,
        "following_step": STEP_INDEX + 1,
        "semantic_validation_complete": False,
        "ready_for_training": False,
        "results": results,
    }

    path = Path(OUTPUT_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    print("\nContinuation comparison complete.")
    print(f"Results saved to: {path}")


if __name__ == "__main__":
    main()
