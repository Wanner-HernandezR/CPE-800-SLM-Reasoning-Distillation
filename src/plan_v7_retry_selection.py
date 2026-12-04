"""Freeze V7 retry selections before generating retry responses."""

import hashlib
import json
import random
from pathlib import Path

from arithmetic_verifier import find_arithmetic_flags

DATA = Path("data/processed/gsm8k_v7_heldout1000_v1.jsonl")
MANIFEST = Path("configs/gsm8k_v7_heldout1000_manifest_v1.json")
PROTOCOL = Path("configs/v7_protocol_v1.json")
BASELINE = Path("results/gsm8k_v7_heldout1000_original_qwen.json")
OUTPUT = Path("configs/v7_retry_selection_v1.json")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    if OUTPUT.exists():
        raise FileExistsError(
            f"Selection plan already exists: {OUTPUT}"
        )

    manifest = read_json(MANIFEST)
    protocol = read_json(PROTOCOL)
    baseline = read_json(BASELINE)

    assert sha256(DATA) == manifest["sha256"]
    assert sha256(DATA) == protocol["dataset_sha256"]
    assert protocol["sample_count"] == 1000
    assert baseline["sample_count"] == 1000
    assert baseline["adapter"] is None
    assert baseline["model"] == protocol["model"]
    assert baseline["dataset"] == str(DATA)
    assert baseline["scoring"] == "evaluate_base.extract_model_answer"

    records = [
        json.loads(line)
        for line in DATA.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    assert len(records) == 1000

    indices = [
        int(row["dataset_index"]) for row in records
    ]

    assert indices == manifest["source_indices"]
    assert len(set(indices)) == 1000

    baseline_by_id = {
        int(row["dataset_index"]): row
        for row in baseline["results"]
    }

    assert len(baseline_by_id) == 1000
    assert set(baseline_by_id) == set(indices)

    flagged = []

    for row in records:
        index = int(row["dataset_index"])
        prediction = baseline_by_id[index]

        assert prediction["question"] == row["question"]

        assert str(prediction["gold_answer"]) == (
            str(row["final_answer"]).replace(",", "")
        )

        response = prediction["response"]
        assert isinstance(response, str)

        # Selection uses only generated response text.
        # It does not inspect whether the answer was correct.
        flags = find_arithmetic_flags(response)

        if flags:
            flagged.append(index)

    flagged = sorted(flagged)
    unflagged = sorted(set(indices) - set(flagged))

    budget = int(protocol["retry"]["budget_per_method"])
    seed = int(protocol["retry"]["selection_seed"])

    assert budget == 100
    assert seed == 20261205

    rng_a = random.Random(seed)
    rng_b = random.Random(seed)

    if len(flagged) >= budget:
        selected_a = rng_a.sample(flagged, budget)
    else:
        selected_a = flagged + rng_a.sample(
            unflagged,
            budget - len(flagged)
        )

    selected_b = rng_b.sample(
        sorted(indices),
        budget
    )

    selected_a = sorted(selected_a)
    selected_b = sorted(selected_b)

    assert len(set(selected_a)) == budget
    assert len(set(selected_b)) == budget

    overlap = sorted(
        set(selected_a) & set(selected_b)
    )

    plan = {
        "experiment": "V7 selective structured retry",
        "protocol": str(PROTOCOL),
        "protocol_sha256": sha256(PROTOCOL),
        "dataset": str(DATA),
        "dataset_sha256": sha256(DATA),
        "baseline": str(BASELINE),
        "baseline_sha256": sha256(BASELINE),
        "selection_seed": seed,
        "budget_per_method": budget,
        "selection_uses_gold_answers": False,
        "flagged_count": len(flagged),
        "flagged_indices": flagged,
        "method_a_indices": selected_a,
        "method_b_indices": selected_b,
        "method_a_verifier_selected": len(
            set(selected_a) & set(flagged)
        ),
        "method_a_random_fill": len(
            set(selected_a) - set(flagged)
        ),
        "method_b_flagged_selected": len(
            set(selected_b) & set(flagged)
        ),
        "selection_overlap_count": len(overlap),
        "selection_overlap_indices": overlap,
        "notes": (
            "V7A prioritizes arithmetic flags; "
            "V7B samples all source indices uniformly. "
            "Both use independent RNG instances with "
            "the frozen seed and identical retry budgets."
        )
    }

    with OUTPUT.open("x", encoding="utf-8") as f:
        json.dump(plan, f, indent=2)

    print("\n===== STEP 65 COMPLETE =====")
    print("Baseline questions:", len(indices))
    print("Verifier-flagged questions:", len(flagged))
    print("Retry budget per method:", budget)
    print("V7A verifier-selected:", plan["method_a_verifier_selected"])
    print("V7A random-fill:", plan["method_a_random_fill"])
    print("V7B flagged selected:", plan["method_b_flagged_selected"])
    print("Questions selected by both:", len(overlap))
    print("Selection plan:", OUTPUT)
    print("Selection plan SHA256:", sha256(OUTPUT))
    print("No previous files modified.")


if __name__ == "__main__":
    main()
