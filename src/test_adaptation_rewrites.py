
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from score_reasoning_steps import (
    SYSTEM_PROMPT,
    calculate_step_nll,
)


MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DATA = "results/gsm8k_reference_step_nll_train256.json"
OUTPUT = "results/adaptation_rewrite_355_pilot.json"

QUESTION_ID = 355
STEP_INDEX = 5


def main():
    with open(DATA, encoding="utf-8") as f:
        data = json.load(f)

    problem = next(
        p for p in data["results"]
        if p["dataset_index"] == QUESTION_ID
    )

    target = next(
        s for s in problem["steps"]
        if s["step_index"] == STEP_INDEX
    )

    alternatives = {
        "original": target["text"],

        "concise_a": (
            "There are 24 red squares and 60 blue "
            "squares, giving 84 red or blue squares."
        ),

        "concise_b": (
            "The 24 red squares and 60 blue squares "
            "total 84 squares."
        ),
    }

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

    context_ids = tokenizer(
        prompt,
        add_special_tokens=False,
    )["input_ids"]

    for step in problem["steps"]:
        if step["step_index"] >= STEP_INDEX:
            break

        ids = tokenizer(
            step["text"] + "\n",
            add_special_tokens=False,
        )["input_ids"]

        context_ids.extend(ids)

    results = []

    for name, text in alternatives.items():
        target_ids = tokenizer(
            text + "\n",
            add_special_tokens=False,
        )["input_ids"]

        if len(context_ids) + len(target_ids) > 512:
            raise ValueError("Sequence exceeds 512 tokens")

        nll = calculate_step_nll(
            model,
            context_ids,
            target_ids,
        )

        results.append({
            "version": name,
            "text": text,
            "tokens": len(target_ids),
            "nll": nll,
        })

        print(
            f"{name}: NLL={nll:.4f}, "
            f"tokens={len(target_ids)}"
        )

    original_nll = results[0]["nll"]

    for result in results:
        result["delta_nll"] = (
            result["nll"] - original_nll
        )

    output = {
        "experiment": "concise_adaptation_pilot",
        "question_id": QUESTION_ID,
        "step_index": STEP_INDEX,
        "saved_original_nll": target["nll"],
        "semantic_review_required": True,
        "results": results,
    }

    path = Path(OUTPUT)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"\nResults saved to: {path}")


if __name__ == "__main__":
    main()
