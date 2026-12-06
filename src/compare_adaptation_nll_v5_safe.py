
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from score_reasoning_steps import (
    SYSTEM_PROMPT,
    calculate_step_nll,
)


def load_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
    )
    parser.add_argument(
        "--nll",
        default="results/gsm8k_reference_step_nll_train256.json",
    )
    parser.add_argument(
        "--adaptations",
        default="results/student_aware_adaptations_train256_v2.json",
    )
    parser.add_argument(
        "--output",
        default="results/student_aware_adaptation_nll_pilot.json",
    )
    parser.add_argument(
        "--max-proposals",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available.")

    if args.max_proposals < 1:
        parser.error("--max-proposals must be positive")

    nll_data = load_json(args.nll)
    adaptation_data = load_json(args.adaptations)

    nll_by_id = {
        int(problem["dataset_index"]): problem
        for problem in nll_data["results"]
    }

    proposals = []

    for problem in adaptation_data["results"]:
        for step in problem["adaptations"]:
            if step["proposed"] is not None:
                proposals.append({
                    "dataset_index": int(
                        problem["dataset_index"]
                    ),
                    **step,
                })

    proposals = proposals[:args.max_proposals]

    print("Loading original student model...")

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype="auto",
    ).to("cuda")

    model.eval()

    results = []
    skipped = 0

    for proposal in proposals:
        problem_id = proposal["dataset_index"]
        problem = nll_by_id[problem_id]

        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": problem["question"],
            },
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

        selected_step = None

        for step in problem["steps"]:
            if step["step_index"] == proposal["step_index"]:
                selected_step = step
                break

            previous_ids = tokenizer(
                step["text"] + "\n",
                add_special_tokens=False,
            )["input_ids"]

            context_ids.extend(previous_ids)

        if selected_step is None:
            raise ValueError(
                f"Missing step for question {problem_id}"
            )

        if selected_step["text"] != proposal["original"]:
            raise ValueError(
                f"Original text mismatch: {problem_id}"
            )

        original_ids = tokenizer(
            proposal["original"] + "\n",
            add_special_tokens=False,
        )["input_ids"]

        adapted_ids = tokenizer(
            proposal["proposed"] + "\n",
            add_special_tokens=False,
        )["input_ids"]

        if (
            len(context_ids) + max(
                len(original_ids),
                len(adapted_ids),
            ) > args.max_length
        ):
            skipped += 1
            continue

        original_nll = calculate_step_nll(
            model, context_ids, original_ids
        )

        adapted_nll = calculate_step_nll(
            model, context_ids, adapted_ids
        )

        delta = adapted_nll - original_nll

        result = {
            "dataset_index": problem_id,
            "step_index": proposal["step_index"],
            "original": proposal["original"],
            "adapted": proposal["proposed"],
            "original_nll_saved": selected_step["nll"],
            "original_nll_recomputed": original_nll,
            "adapted_nll": adapted_nll,
            "delta_nll": delta,
            "original_tokens": len(original_ids),
            "adapted_tokens": len(adapted_ids),
            "lower_nll": delta < 0,
        }

        results.append(result)

        print(
            f"\nQuestion {problem_id}, "
            f"Step {proposal['step_index']}"
        )
        print(f"Original NLL: {original_nll:.4f}")
        print(f"Adapted NLL:  {adapted_nll:.4f}")
        print(f"Delta NLL:    {delta:+.4f}")
        print(
            f"Tokens: {len(original_ids)} -> "
            f"{len(adapted_ids)}"
        )

        if abs(
            original_nll - float(selected_step["nll"])
        ) > 0.005:
            print(
                "WARNING: Recomputed original NLL "
                "differs from saved NLL."
            )

    lower = sum(r["lower_nll"] for r in results)

    output = {
        "experiment": "adaptation_nll_comparison_pilot",
        "model": args.model,
        "nll_source": args.nll,
        "adaptation_source": args.adaptations,
        "evaluated": len(results),
        "skipped": skipped,
        "lower_nll_count": lower,
        "higher_or_equal_nll_count": len(results) - lower,
        "results": results,
    }

    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("x", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    print("\nComparison complete")
    print(f"Adaptations evaluated: {len(results)}")
    print(f"Lower adapted NLL: {lower}")
    print(f"Higher/equal adapted NLL: {len(results) - lower}")
    print(f"Skipped: {skipped}")
    print(f"Results saved to: {path}")


if __name__ == "__main__":
    main()
