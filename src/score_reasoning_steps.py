
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


SYSTEM_PROMPT = (
    "Solve the math problem step by step. "
    "At the end, give only the final numerical answer "
    "in the format FINAL_ANSWER: <number>."
)


def split_reasoning(reasoning):
    # Initial segmentation: one nonempty reference line per step.
    return [
        line.strip()
        for line in reasoning.splitlines()
        if line.strip()
    ]


@torch.inference_mode()
def calculate_step_nll(model, context_ids, target_ids):
    tokens = context_ids + target_ids

    input_ids = torch.tensor(
        [tokens],
        dtype=torch.long,
        device=model.device,
    )

    logits = model(input_ids=input_ids).logits

    start = len(context_ids) - 1
    end = start + len(target_ids)

    step_logits = logits[0, start:end, :].float()

    targets = torch.tensor(
        target_ids,
        dtype=torch.long,
        device=model.device,
    )

    loss = F.cross_entropy(
        step_logits,
        targets,
        reduction="mean",
    )

    return loss.item()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
    )
    parser.add_argument(
        "--data",
        default="data/processed/gsm8k_reference_cot_train.jsonl",
    )
    parser.add_argument(
        "--output",
        default="results/gsm8k_reference_step_nll_pilot.json",
    )
    parser.add_argument("--max-samples", type=int, default=3)
    parser.add_argument("--max-length", type=int, default=512)

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required.")

    if args.max_samples < 1:
        parser.error("--max-samples must be positive")

    print("Loading original student model...")

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype="auto",
    ).to("cuda")

    model.eval()

    records = []

    with open(args.data, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

            if len(records) >= args.max_samples:
                break

    results = []
    skipped = 0

    for record in records:
        steps = split_reasoning(record["reasoning"])

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": record["question"]},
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

        step_results = []
        too_long = False

        for index, step in enumerate(steps, start=1):
            target_ids = tokenizer(
                step + "\n",
                add_special_tokens=False,
            )["input_ids"]

            if len(context_ids) + len(target_ids) > args.max_length:
                too_long = True
                break

            nll = calculate_step_nll(
                model,
                context_ids,
                target_ids,
            )

            step_results.append({
                "step_index": index,
                "text": step,
                "tokens": len(target_ids),
                "nll": nll,
            })

            # Condition the next step on the prior reference steps.
            context_ids.extend(target_ids)

        if too_long or not step_results:
            skipped += 1
            continue

        results.append({
            "dataset_index": record["dataset_index"],
            "source": record["source"],
            "question": record["question"],
            "final_answer": record["final_answer"],
            "steps": step_results,
        })

        print(
            f"Question {record['dataset_index']}: "
            f"{len(step_results)} steps scored"
        )

        for step in step_results:
            print(
                f"  Step {step['step_index']}: "
                f"NLL = {step['nll']:.4f} "
                f"({step['tokens']} tokens)"
            )

    output = {
        "experiment": "reference_step_nll_pilot",
        "model": args.model,
        "data": args.data,
        "max_length": args.max_length,
        "segmentation": "nonempty_reference_lines",
        "context": "question_and_previous_reference_steps",
        "processed": len(results),
        "skipped": skipped,
        "results": results,
    }

    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    print(f"\nNLL results saved to: {path}")


if __name__ == "__main__":
    main()
