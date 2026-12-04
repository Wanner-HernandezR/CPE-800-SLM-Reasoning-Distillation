
"""
Student-aware step-level loss weighting for GSM8K.

CPE 800 - Student-Aware Step-Level Reasoning Distillation

Controlled experiment:
- Preserve the original reference reasoning.
- Give ADAPT_CANDIDATE steps greater training weight.
- Keep other reasoning steps and final answers at weight 1.0.
- Compare against the existing Full-CoT 1024-example baseline.

This is a weighting ablation, not the complete
KEEP / ADAPT / REMOVE implementation.
"""

import argparse
import json
import math
from pyexpat.errors import messages
import random

from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


SYSTEM_PROMPT = (
    "Solve the math problem step by step. "
    "At the end, give only the final numerical answer "
    "in the format FINAL_ANSWER: <number>."
)


# ---------------------------------------------------------
# 1. Load and validate the existing research data
# ---------------------------------------------------------

def read_inputs(data_path, decisions_path):

    records = []

    with Path(data_path).open(
        encoding="utf-8"
    ) as file:

        for line in file:

            if line.strip():
                records.append(json.loads(line))

    with Path(decisions_path).open(
        encoding="utf-8"
    ) as file:

        decisions = json.load(file)

    by_id = {}

    for problem in decisions["results"]:

        qid = int(problem["dataset_index"])

        if qid in by_id:
            raise ValueError(
                f"Duplicate decision question ID: {qid}"
            )

        by_id[qid] = problem["decisions"]

    record_ids = [
        int(record["dataset_index"])
        for record in records
    ]

    if len(record_ids) != len(set(record_ids)):
        raise ValueError(
            "Duplicate question IDs in training data"
        )

    if set(record_ids) != set(by_id):
        raise ValueError(
            "Training and decision question IDs differ"
        )

    counts = Counter()

    for record in records:

        qid = int(record["dataset_index"])

        original_steps = [
            step.strip()
            for step in record["reasoning"].splitlines()
            if step.strip()
        ]

        planned = by_id[qid]

        if len(original_steps) != len(planned):
            raise ValueError(
                f"Reasoning step count mismatch for {qid}"
            )

        for index, (text, decision) in enumerate(
            zip(original_steps, planned),
            start=1
        ):

            if (
                int(decision["step_index"]) != index
                or decision["text"] != text
            ):
                raise ValueError(
                    f"Reasoning step mismatch for "
                    f"{qid}, step {index}"
                )

            action = decision["action"]

            if action not in {
                "KEEP",
                "KEEP_REVIEW",
                "ADAPT_CANDIDATE"
            }:
                raise ValueError(
                    f"Unsupported decision: {action}"
                )

            counts[action] += 1

    return records, by_id, counts


# ---------------------------------------------------------
# 2. Tokenize reasoning and assign student-aware weights
# ---------------------------------------------------------

def token_weighted_example(
    record,
    decisions,
    tokenizer,
    max_length,
    adapt_weight,
    protect_final_step=False,
    final_answer_weight=1.0
):

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": record["question"]
        }
    ]

    # Support Transformers versions returning either
    # token IDs directly or a dictionary.
    prompt_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True
    )

    # Handle BatchEncoding, dictionaries, tensors, and lists.
    if hasattr(prompt_ids, "input_ids"):
        prompt_ids = prompt_ids.input_ids
    elif isinstance(prompt_ids, dict):
        prompt_ids = prompt_ids["input_ids"]

    if hasattr(prompt_ids, "tolist"):
        prompt_ids = prompt_ids.tolist()

    if isinstance(prompt_ids, (list, tuple)):
        if prompt_ids and isinstance(prompt_ids[0], list):
            prompt_ids = prompt_ids[0]

        prompt_ids = list(prompt_ids)
    else:
        raise TypeError(
            f"Unexpected tokenizer output: {type(prompt_ids)}"
        )

    if not prompt_ids or not all(
        isinstance(token_id, int) for token_id in prompt_ids
    ):
        raise ValueError("Invalid prompt token IDs")

    reasoning = record["reasoning"]

    target_response = (
        f"{reasoning}\n"
        f"FINAL_ANSWER: {record['final_answer']}"
    )

    encoding = tokenizer(
        target_response,
        add_special_tokens=False,
        return_offsets_mapping=True
    )

    target_ids = list(
        encoding["input_ids"]
    )

    offsets = list(
        encoding["offset_mapping"]
    )

    # Locate exact reference-step character spans.
    # Do not rewrite the reference reasoning.
    spans = []
    cursor = 0

    for decision in decisions:

        text = decision["text"]

        start = reasoning.find(
            text,
            cursor
        )

        if start < 0:
            raise ValueError(
                f"Cannot locate step "
                f"{decision['step_index']} "
                f"for question "
                f"{record['dataset_index']}"
            )

        end = start + len(text)

        action = decision["action"]

        if (
            protect_final_step
            and len(spans) == len(decisions) - 1
        ):
            action = "KEEP"

        spans.append(
            (
                start,
                end,
                action
            )
        )

        cursor = end

    # Default weight for every target token.
    token_weights = [
        1.0
    ] * len(target_ids)

    weighted_by_step = Counter()

    for token_index, (
        token_start,
        token_end
    ) in enumerate(offsets):

        if token_end <= token_start:
            continue

        for step_number, (
            start,
            end,
            action
        ) in enumerate(spans, start=1):

            overlaps = (
                token_start < end
                and token_end > start
            )

            if (
                action == "ADAPT_CANDIDATE"
                and overlaps
            ):

                token_weights[
                    token_index
                ] = adapt_weight

                weighted_by_step[
                    step_number
                ] += 1

                break

    # Verify every adaptation candidate receives
    # at least one weighted token.
    for step_number, (
        start,
        end,
        action
    ) in enumerate(spans, start=1):

        if action != "ADAPT_CANDIDATE":
            continue

        if weighted_by_step[step_number] == 0:
            raise ValueError(
                f"No weighted tokens for "
                f"question {record['dataset_index']}, "
                f"step {step_number}"
            )


    # Apply optional extra weight to final numerical answer tokens.
    # Keep FINAL_ANSWER label and EOS token at normal weight.
    # With the default 1.0, existing behavior is unchanged.
    if final_answer_weight != 1.0:
        answer_start = len(reasoning) + len("\nFINAL_ANSWER: ")
        answer_end = len(target_response)

        if target_response[answer_start:answer_end] != str(
            record["final_answer"]
        ):
            raise ValueError("Final-answer span mismatch")

        answer_token_indices = [
            i for i, (start, end) in enumerate(offsets)
            if end > start
            and start < answer_end
            and end > answer_start
        ]

        if not answer_token_indices:
            raise ValueError("No final-answer tokens identified")

        for i in answer_token_indices:
            token_weights[i] = final_answer_weight

    # Include the EOS token at normal weight.
    target_ids.append(
        tokenizer.eos_token_id
    )

    token_weights.append(1.0)

    input_ids = (
        prompt_ids + target_ids
    )

    if len(input_ids) > max_length:
        return None

    return {
        "input_ids": input_ids,
        "target_ids": target_ids,
        "prompt_length": len(prompt_ids),
        "token_weights": token_weights,
        "weighted_token_count": sum(
            weight != 1.0
            for weight in token_weights
        )
    }


# ---------------------------------------------------------
# 3. Prepare and validate training examples
# ---------------------------------------------------------

def prepare_examples(
    records,
    by_id,
    tokenizer,
    max_length,
    adapt_weight,
    protect_final_step=False,
    final_answer_weight=1.0
):

    examples = []
    skipped = 0

    for record in records:

        qid = int(
            record["dataset_index"]
        )

        example = token_weighted_example(
            record=record,
            decisions=by_id[qid],
            tokenizer=tokenizer,
            max_length=max_length,
            adapt_weight=adapt_weight,
            protect_final_step=protect_final_step,
            final_answer_weight=final_answer_weight
        )

        if example is None:
            skipped += 1
        else:
            examples.append(example)

    print(
        f"Valid training examples: "
        f"{len(examples)}"
    )

    print(
        f"Skipped (too long): {skipped}"
    )

    total_weighted_tokens = sum(
        example["weighted_token_count"]
        for example in examples
    )

    print(
        "Weighted target tokens:",
        total_weighted_tokens
    )

    if not examples:
        raise ValueError(
            "No examples fit within max_length"
        )

    return examples


# ---------------------------------------------------------
# 4. Training configuration and entry point
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        default=(
            "data/processed/"
            "gsm8k_reference_cot_train1024.jsonl"
        )
    )

    parser.add_argument(
        "--decisions",
        default=(
            "results/"
            "student_aware_decisions_train1024.json"
        )
    )

    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-0.5B-Instruct"
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=1024
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=512
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-4
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--adapt-weight",
        type=float,
        default=1.5
    )

    parser.add_argument(
        "--final-answer-weight",
        type=float,
        default=1.0,
        help="Loss weight for final numerical answer tokens"
    )

    parser.add_argument(
        "--output",
        default=(
            "checkpoints/"
            "gsm8k_student_aware_weighted_1024"
        )
    )

    parser.add_argument(
        "--protect-final-step",
        action="store_true",
        help="Preserve normal weight on the final reasoning step"
    )

    parser.add_argument(
        "--check-only",
        action="store_true",
        help=(
            "Validate data and token alignment "
            "without loading the model"
        )
    )

    args = parser.parse_args()

    # Validate training configuration.

    if (
        args.max_steps < 1
        or args.max_length < 32
    ):
        parser.error(
            "Invalid training limits"
        )

    if (
        not math.isfinite(args.adapt_weight)
        or args.adapt_weight <= 0.0
    ):
        parser.error(
            "--adapt-weight must be finite "
            "and greater than 0.0"
        )

    if (
        not math.isfinite(args.final_answer_weight)
        or args.final_answer_weight <= 0.0
    ):
        parser.error(
            "--final-answer-weight must be finite "
            "and greater than 0.0"
        )

    # Load prepared training records and decisions.

    print(
        "Loading dataset and "
        "student-aware decisions...",
        flush=True
    )

    records, by_id, counts = read_inputs(
        args.data,
        args.decisions
    )

    print(
        f"Matched questions: {len(records)}"
    )

    print(
        f"Step decisions: {dict(counts)}"
    )

    # Load tokenizer.

    print(
        "Loading tokenizer...",
        flush=True
    )

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        use_fast=True
    )

    if not tokenizer.is_fast:
        raise RuntimeError(
            "Fast tokenizer required "
            "for token offset alignment"
        )

    if tokenizer.eos_token_id is None:
        raise RuntimeError(
            "Tokenizer has no EOS token"
        )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = (
            tokenizer.eos_token
        )

    # Build token-weighted examples.

    examples = prepare_examples(
        records=records,
        by_id=by_id,
        tokenizer=tokenizer,
        max_length=args.max_length,
        adapt_weight=args.adapt_weight,
        protect_final_step=args.protect_final_step,
        final_answer_weight=args.final_answer_weight
    )

    if args.check_only:

        print(
            "Alignment check: PASSED"
        )

        print(
            "No model loaded "
            "and no checkpoint written"
        )

        return

    # Protect existing checkpoints.

    output_path = Path(
        args.output
    )

    if output_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite: "
            f"{output_path}"
        )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not available"
        )

    # Reproducible training setup.

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(
        args.seed
    )

    random.shuffle(examples)

    # Load base student model.

    print(
        "Loading student model...",
        flush=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float32
    ).to("cuda")

    model.config.use_cache = False

    # Match the Full-CoT LoRA configuration.

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=[
            "q_proj",
            "v_proj"
        ],
        bias="none",
        task_type=TaskType.CAUSAL_LM
    )

    model = get_peft_model(
        model,
        lora_config
    )

    model.print_trainable_parameters()
    model.train()

    optimizer = torch.optim.AdamW(
        (
            parameter
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
        lr=args.learning_rate
    )

    scaler = torch.amp.GradScaler(
        "cuda"
    )

    steps = min(
        args.max_steps,
        len(examples)
    )

    losses = []

    torch.cuda.reset_peak_memory_stats()

    print(
        f"Starting weighted training: "
        f"{steps} steps",
        flush=True
    )

    # -----------------------------------------------------
    # 5. Student-aware weighted training loop
    # -----------------------------------------------------

    for index in range(steps):

        example = examples[index]

        input_ids = torch.tensor(
            [example["input_ids"]],
            dtype=torch.long,
            device="cuda"
        )

        target_ids = torch.tensor(
            example["target_ids"],
            dtype=torch.long,
            device="cuda"
        )

        weights = torch.tensor(
            example["token_weights"],
            dtype=torch.float32,
            device="cuda"
        )

        prompt_length = (
            example["prompt_length"]
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        with torch.autocast(
            "cuda",
            dtype=torch.float16
        ):

            logits = model(
                input_ids=input_ids,
                attention_mask=(
                    torch.ones_like(input_ids)
                )
            ).logits

            # Autoregressive prediction:
            # logits at position p-1 predict token p.

            predicted = logits[
                0,
                prompt_length - 1:-1,
                :
            ].float()

            if (
                predicted.shape[0]
                != target_ids.shape[0]
            ):
                raise RuntimeError(
                    "Target/logit alignment mismatch"
                )

            # Calculate loss independently per token.

            token_loss = F.cross_entropy(
                predicted,
                target_ids,
                reduction="none"
            )

            # Weighted, normalized loss.

            loss = (
                (token_loss * weights).sum()
                / weights.sum()
            )

        if not math.isfinite(loss.item()):
            raise RuntimeError(
                f"Non-finite loss at "
                f"step {index + 1}"
            )

        scaler.scale(loss).backward()

        scaler.unscale_(
            optimizer
        )

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        scaler.step(
            optimizer
        )

        scaler.update()

        losses.append(
            loss.item()
        )

        print(
            f"Step {index + 1}/{steps} "
            f"| Weighted loss: "
            f"{loss.item():.4f}",
            flush=True
        )

    # -----------------------------------------------------
    # 6. Save separate experimental checkpoint
    # -----------------------------------------------------

    output_path.mkdir(
        parents=True,
        exist_ok=False
    )

    model.save_pretrained(
        output_path
    )

    tokenizer.save_pretrained(
        output_path
    )

    summary = {
        "experiment": (
            "gsm8k_student_aware_"
            "step_loss_weighting_ablation"
        ),
        "method_status": (
            "weighting_only_"
            "not_full_keep_adapt_remove"
        ),
        "data_source": str(
            args.data
        ),
        "decision_source": str(
            args.decisions
        ),
        "base_model": args.model,
        "optimizer_steps": steps,
        "max_length": args.max_length,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "adapt_candidate_token_weight": (
            args.adapt_weight
        ),
        "other_token_weight": 1.0,
        "decision_counts": dict(
            counts
        ),
        "losses": losses,
        "average_weighted_loss": (
            sum(losses) / len(losses)
        )
    }

    with (
        output_path / "training_summary.json"
    ).open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=2
        )

    peak_gb = (
        torch.cuda.max_memory_allocated()
        / (1024 ** 3)
    )

    print(
        f"Average weighted loss: "
        f"{summary['average_weighted_loss']:.4f}"
    )

    print(
        f"Peak allocated GPU memory: "
        f"{peak_gb:.2f} GB"
    )

    print(
        f"Adapter saved to: "
        f"{output_path}"
    )

    print(
        "Student-aware weighting "
        "ablation training complete."
    )


# ---------------------------------------------------------
# 7. Execute main()
# ---------------------------------------------------------

if __name__ == "__main__":
    main()
