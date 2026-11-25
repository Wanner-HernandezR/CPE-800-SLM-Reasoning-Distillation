
import argparse
import json
import math
import random
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_examples(path, tokenizer, max_length):
    examples = []
    skipped = 0

    with open(path, encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)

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
                    "content": record["question"],
                },
            ]

            prompt_encoding = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
            )

            prompt_ids = (prompt_encoding if isinstance(prompt_encoding, list) else prompt_encoding["input_ids"])

            target_response = (
                f"{record['reasoning']}\n"
                f"FINAL_ANSWER: {record['final_answer']}"
            )

            answer_ids = tokenizer(
                target_response,
                add_special_tokens=False,
            )["input_ids"]

            answer_ids.append(tokenizer.eos_token_id)

            input_ids = prompt_ids + answer_ids

            if len(input_ids) > max_length:
                skipped += 1
                continue

            labels = [-100] * len(prompt_ids) + answer_ids

            examples.append({
                "input_ids": input_ids,
                "labels": labels,
            })

    print(f"Valid training examples: {len(examples)}")
    print(f"Skipped (too long): {skipped}")

    if not examples:
        raise ValueError("No examples fit within max_length.")

    return examples


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        default="data/processed/gsm8k_reference_cot_pilot.jsonl",
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
    )
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        default="checkpoints/gsm8k_reference_cot_pilot",
    )

    args = parser.parse_args()

    if args.max_steps < 1 or args.max_length < 32:
        parser.error("Invalid training limits.")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    examples = load_examples(
        args.data, tokenizer, args.max_length
    )

    random.shuffle(examples)

    print("Loading student model...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float32,
    ).to("cuda")

    model.config.use_cache = False

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    model.train()

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.learning_rate,
    )

    scaler = torch.amp.GradScaler("cuda")
    steps = min(args.max_steps, len(examples))
    losses = []

    torch.cuda.reset_peak_memory_stats()

    print(f"Starting training: {steps} steps")

    for index in range(steps):
        example = examples[index]

        input_ids = torch.tensor(
            [example["input_ids"]],
            dtype=torch.long,
            device="cuda",
        )

        labels = torch.tensor(
            [example["labels"]],
            dtype=torch.long,
            device="cuda",
        )

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast("cuda", dtype=torch.float16):
            outputs = model(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                labels=labels,
            )
            loss = outputs.loss

        if not math.isfinite(loss.item()):
            raise RuntimeError(
                f"Non-finite loss at step {index + 1}"
            )

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=1.0
        )

        scaler.step(optimizer)
        scaler.update()

        losses.append(loss.item())
        print(
            f"Step {index + 1}/{steps} "
            f"| Loss: {loss.item():.4f}"
        )

    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)

    summary = {
        "experiment": "gsm8k_reference_cot_pilot",
        "data_source": str(args.data),
        "base_model": args.model,
        "optimizer_steps": steps,
        "max_length": args.max_length,
        "seed": args.seed,
        "losses": losses,
        "average_loss": sum(losses) / len(losses),
    }

    with (output_path / "training_summary.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=2)

    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

    print(f"Average loss: {summary['average_loss']:.4f}")
    print(f"Peak allocated GPU memory: {peak_gb:.2f} GB")
    print(f"Adapter saved to: {output_path}")
    print("Training pilot complete.")


if __name__ == "__main__":
    main()
