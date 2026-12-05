"""V7: Frozen verifier-prioritized versus random structured retries.

Uses the original Qwen model without LoRA.
Resumes from individual, non-overwritten retry checkpoints.
"""

import argparse
import hashlib
import json
import os
import tempfile
from math import comb
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from evaluate_base import extract_model_answer

DATA = Path("data/processed/gsm8k_v7_heldout1000_v1.jsonl")
PROTOCOL = Path("configs/v7_protocol_v1.json")
PLAN = Path("configs/v7_retry_selection_v1.json")
BASELINE = Path("results/gsm8k_v7_heldout1000_original_qwen.json")

PROGRESS = Path("results/v7_retry_progress_v1")

OUTPUT_A = Path("results/gsm8k_v7a_verifier_prioritized_100.json")
OUTPUT_B = Path("results/gsm8k_v7b_random_100.json")
OUTPUT_SUMMARY = Path("results/gsm8k_v7_summary_v1.json")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_new_json(path, data):
    """Write without replacing an existing research artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)

    # If recovering after an interrupted final save,
    # only accept an existing file with identical content.
    if path.exists():
        if read_json(path) != data:
            raise FileExistsError(
                f"Existing file differs; refusing overwrite: {path}"
            )
        return

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=".v7_temp_",
            suffix=".json",
            dir=path.parent,
            delete=False,
        ) as f:
            temp_path = Path(f.name)
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())

        # Hard-link creation fails if the destination exists.
        # Unlike os.replace(), it cannot overwrite the target.
        os.link(temp_path, path)

    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def exact_mcnemar(b, c):
    n = b + c

    if n == 0:
        return 1.0

    tail = sum(
        comb(n, i)
        for i in range(min(b, c) + 1)
    )

    return min(1.0, 2.0 * tail / (2 ** n))


def load_and_validate():
    protocol = read_json(PROTOCOL)
    plan = read_json(PLAN)
    baseline = read_json(BASELINE)

    assert protocol["experiment"] == "V7 selective structured retry"
    assert digest(DATA) == protocol["dataset_sha256"]

    assert plan["protocol_sha256"] == digest(PROTOCOL)
    assert plan["dataset_sha256"] == digest(DATA)
    assert plan["baseline_sha256"] == digest(BASELINE)

    assert protocol["model"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert protocol["baseline"]["adapter"] is None
    assert protocol["baseline"]["do_sample"] is False
    assert protocol["baseline"]["max_new_tokens"] == 512

    assert protocol["retry"]["do_sample"] is False
    assert protocol["retry"]["max_new_tokens"] == 512
    assert protocol["retry"]["user_prompt"] == "{question}"
    assert protocol["retry"]["same_retry_prompt_for_both_methods"] is True

    assert protocol["retry"]["budget_per_method"] == 100
    assert plan["budget_per_method"] == 100
    assert plan["selection_seed"] == protocol["retry"]["selection_seed"]
    assert plan["selection_uses_gold_answers"] is False

    assert baseline["model"] == protocol["model"]
    assert baseline["adapter"] is None
    assert baseline["dataset"] == str(DATA)
    assert baseline["sample_count"] == 1000
    assert baseline["correct"] == 501
    assert baseline["scoring"] == "evaluate_base.extract_model_answer"

    records = [
        json.loads(line)
        for line in DATA.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    assert len(records) == 1000

    data_by_id = {
        int(row["dataset_index"]): row
        for row in records
    }

    baseline_by_id = {
        int(row["dataset_index"]): row
        for row in baseline["results"]
    }

    assert len(data_by_id) == 1000
    assert len(baseline_by_id) == 1000
    assert set(data_by_id) == set(baseline_by_id)

    for idx, record in data_by_id.items():
        original = baseline_by_id[idx]

        assert original["question"] == record["question"]
        assert str(original["gold_answer"]) == str(
            record["final_answer"]
        ).replace(",", "")

        assert bool(original["correct"]) == (
            original["predicted_answer"] == original["gold_answer"]
        )

    assert sum(
        bool(row["correct"])
        for row in baseline_by_id.values()
    ) == 501

    a = set(int(i) for i in plan["method_a_indices"])
    b = set(int(i) for i in plan["method_b_indices"])
    flagged = set(int(i) for i in plan["flagged_indices"])

    assert len(a) == len(b) == 100
    assert len(flagged) == plan["flagged_count"] == 28
    assert a <= set(data_by_id)
    assert b <= set(data_by_id)
    assert flagged <= a

    assert len(a & flagged) == plan["method_a_verifier_selected"]
    assert len(a - flagged) == plan["method_a_random_fill"]
    assert len(b & flagged) == plan["method_b_flagged_selected"]
    assert sorted(a & b) == plan["selection_overlap_indices"]

    union = sorted(a | b)

    assert len(union) == 185

    return (
        protocol,
        plan,
        data_by_id,
        baseline_by_id,
        a,
        b,
        union,
    )


def load_progress(union, data_by_id):
    saved = {}
    selected = set(union)

    if not PROGRESS.exists():
        return saved

    for path in sorted(PROGRESS.glob("*.json")):
        idx = int(path.stem)

        if idx not in selected:
            raise ValueError(
                f"Unexpected retry checkpoint: {path}"
            )

        item = read_json(path)

        assert item["dataset_index"] == idx
        assert item["protocol_sha256"] == digest(PROTOCOL)
        assert item["plan_sha256"] == digest(PLAN)
        assert item["baseline_sha256"] == digest(BASELINE)

        assert item["question"] == data_by_id[idx]["question"]
        assert item["gold_answer"] == str(
            data_by_id[idx]["final_answer"]
        ).replace(",", "")

        assert item["retry_prediction"] == extract_model_answer(
            item["retry_response"]
        )

        assert item["retry_correct"] == (
            item["retry_prediction"] == item["gold_answer"]
        )

        saved[idx] = item

    return saved


def generate_retry(model, tokenizer, question, system_prompt):
    # The retry has no access to the initial solution,
    # verifier flags, or reference answer.
    messages = [
        {
            "role": "system",
            "content": system_prompt,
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
            max_new_tokens=512,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    tokens = outputs[0, inputs["input_ids"].shape[1]:]

    return tokenizer.decode(
        tokens,
        skip_special_tokens=True,
    )


def build_method(name, selected, baseline_by_id, progress):
    rows = []

    for idx in sorted(baseline_by_id):
        original = baseline_by_id[idx]
        retry = progress.get(idx) if idx in selected else None

        baseline_correct = bool(original["correct"])

        final_prediction = (
            retry["retry_prediction"]
            if retry is not None
            else original["predicted_answer"]
        )

        final_correct = (
            final_prediction == original["gold_answer"]
        )

        rows.append({
            "dataset_index": idx,
            "gold_answer": original["gold_answer"],
            "baseline_prediction": original["predicted_answer"],
            "baseline_correct": baseline_correct,
            "retry_attempted": retry is not None,
            "retry_prediction": (
                retry["retry_prediction"]
                if retry is not None
                else None
            ),
            "final_prediction": final_prediction,
            "correct": final_correct,
        })

    corrected = sum(
        not row["baseline_correct"] and row["correct"]
        for row in rows
    )

    regressed = sum(
        row["baseline_correct"] and not row["correct"]
        for row in rows
    )

    final_correct = sum(
        row["correct"] for row in rows
    )

    assert len(rows) == 1000
    assert sum(row["retry_attempted"] for row in rows) == 100
    assert final_correct == 501 + corrected - regressed

    return {
        "experiment": "V7 selective structured retry",
        "method": name,
        "protocol_sha256": digest(PROTOCOL),
        "plan_sha256": digest(PLAN),
        "baseline_sha256": digest(BASELINE),
        "sample_count": 1000,
        "retry_count": 100,
        "baseline_correct": 501,
        "baseline_accuracy": 0.501,
        "corrected": corrected,
        "regressed": regressed,
        "net_change": corrected - regressed,
        "final_correct": final_correct,
        "final_accuracy": final_correct / 1000,
        "exact_mcnemar_vs_baseline": exact_mcnemar(
            regressed, corrected
        ),
        "scoring": "evaluate_base.extract_model_answer",
        "results": rows,
    }


def compare_methods(a_result, b_result):
    a_by_id = {
        row["dataset_index"]: row
        for row in a_result["results"]
    }

    b_by_id = {
        row["dataset_index"]: row
        for row in b_result["results"]
    }

    assert set(a_by_id) == set(b_by_id)

    a_only = sum(
        a_by_id[idx]["correct"] and not b_by_id[idx]["correct"]
        for idx in a_by_id
    )

    b_only = sum(
        b_by_id[idx]["correct"] and not a_by_id[idx]["correct"]
        for idx in a_by_id
    )

    return {
        "experiment": "V7 selective structured retry",
        "protocol_sha256": digest(PROTOCOL),
        "plan_sha256": digest(PLAN),
        "baseline_sha256": digest(BASELINE),
        "sample_count": 1000,
        "baseline_correct": 501,
        "baseline_accuracy": 0.501,
        "v7a_correct": a_result["final_correct"],
        "v7a_accuracy": a_result["final_accuracy"],
        "v7a_corrected": a_result["corrected"],
        "v7a_regressed": a_result["regressed"],
        "v7b_correct": b_result["final_correct"],
        "v7b_accuracy": b_result["final_accuracy"],
        "v7b_corrected": b_result["corrected"],
        "v7b_regressed": b_result["regressed"],
        "v7a_only_correct": a_only,
        "v7b_only_correct": b_only,
        "exact_mcnemar_v7a_vs_v7b": exact_mcnemar(
            a_only, b_only
        ),
        "note": (
            "Project-held-out GSM8K training split. "
            "Same frozen structured retry prompt; "
            "same 100-retry budget per method. "
            "No manual primary-score corrections."
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and report pending work; no GPU inference.",
    )
    args = parser.parse_args()

    (
        protocol,
        plan,
        data_by_id,
        baseline_by_id,
        a,
        b,
        union,
    ) = load_and_validate()

    progress = load_progress(union, data_by_id)

    remaining = [
        idx for idx in union
        if idx not in progress
    ]

    print("\n===== V7 EVALUATION PREFLIGHT =====")
    print("Baseline accuracy: 501/1000 (50.10%)")
    print("Verifier-flagged:", plan["flagged_count"])
    print("V7A retry budget:", len(a))
    print("V7B retry budget:", len(b))
    print("Selection overlap:", len(a & b))
    print("Unique retry generations:", len(union))
    print("Already checkpointed:", len(progress))
    print("Remaining generations:", len(remaining))
    print("Plan SHA256 verified:", digest(PLAN))

    if args.dry_run:
        print("DRY RUN PASSED — no new files created.")
        return

    if remaining:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required.")

        PROGRESS.mkdir(parents=True, exist_ok=True)

        tokenizer = AutoTokenizer.from_pretrained(
            protocol["model"]
        )

        model = AutoModelForCausalLM.from_pretrained(
            protocol["model"],
            torch_dtype="auto",
            device_map="auto",
        )

        model.eval()

        system_prompt = protocol["retry"]["system_prompt"]

        for idx in tqdm(remaining, desc="V7 structured retries"):
            record = data_by_id[idx]

            response = generate_retry(
                model,
                tokenizer,
                record["question"],
                system_prompt,
            )

            prediction = extract_model_answer(response)
            gold = str(record["final_answer"]).replace(",", "")

            checkpoint = {
                "dataset_index": idx,
                "question": record["question"],
                "gold_answer": gold,
                "protocol_sha256": digest(PROTOCOL),
                "plan_sha256": digest(PLAN),
                "baseline_sha256": digest(BASELINE),
                "retry_response": response,
                "retry_prediction": prediction,
                "retry_correct": prediction == gold,
            }

            checkpoint_path = PROGRESS / f"{idx}.json"

            write_new_json(checkpoint_path, checkpoint)
            progress[idx] = checkpoint

        del model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    assert set(progress) == set(union)

    method_a = build_method(
        "V7A verifier-prioritized",
        a,
        baseline_by_id,
        progress,
    )

    method_b = build_method(
        "V7B random selection",
        b,
        baseline_by_id,
        progress,
    )

    summary = compare_methods(method_a, method_b)

    write_new_json(OUTPUT_A, method_a)
    write_new_json(OUTPUT_B, method_b)
    write_new_json(OUTPUT_SUMMARY, summary)

    print("\n===== V7 EVALUATION COMPLETE =====")
    print("Original Qwen: 501/1000 = 50.10%")

    print(
        f"V7A: {method_a['final_correct']}/1000 = "
        f"{method_a['final_accuracy']:.2%}"
    )

    print(
        f"  Corrected: {method_a['corrected']} | "
        f"Regressed: {method_a['regressed']}"
    )

    print(
        f"V7B: {method_b['final_correct']}/1000 = "
        f"{method_b['final_accuracy']:.2%}"
    )

    print(
        f"  Corrected: {method_b['corrected']} | "
        f"Regressed: {method_b['regressed']}"
    )

    print(
        "Exact McNemar p (V7A vs V7B):",
        f"{summary['exact_mcnemar_v7a_vs_v7b']:.6f}"
    )

    print("V7A results:", OUTPUT_A)
    print("V7B results:", OUTPUT_B)
    print("Combined summary:", OUTPUT_SUMMARY)
    print("Existing research files preserved.")


if __name__ == "__main__":
    main()
