"""Reproduce frozen V8 arithmetic-correction evaluation."""

import hashlib
import json
from math import comb
from pathlib import Path

from v8_arithmetic_guard_v1 import number, guarded_correction

PROTOCOL = Path("configs/v8_protocol_v1.json")
MANIFEST = Path("configs/gsm8k_v8_holdout1000_manifest_v1.json")
BASELINE = Path("results/gsm8k_v8_holdout1000_original_qwen.json")
OUTPUT = Path("results/gsm8k_v8_holdout1000_guarded_v1.json")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(
        1.0,
        2 * sum(comb(n, i) for i in range(min(b, c) + 1))
        / (2 ** n)
    )


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing overwrite: {OUTPUT}")

    protocol = load(PROTOCOL)
    manifest = load(MANIFEST)
    baseline = load(BASELINE)

    assert sha256(Path(protocol["dataset"])) == protocol["dataset_sha256"]
    assert manifest["sha256"] == protocol["dataset_sha256"]

    for key, path in [
        ("correction_sha256", "src/v8_arithmetic_guard_v1.py"),
        ("verifier_sha256", "src/arithmetic_verifier.py"),
        ("evaluator_sha256", "src/evaluate_validation.py"),
        ("extractor_source_sha256", "src/evaluate_base.py"),
    ]:
        assert protocol[key] == sha256(Path(path))

    assert baseline["model"] == protocol["model"]
    assert baseline["adapter"] is None
    assert baseline["dataset"] == protocol["dataset"]
    assert baseline["sample_count"] == 1000
    assert len(baseline["results"]) == 1000

    assert [
        int(r["dataset_index"]) for r in baseline["results"]
    ] == manifest["source_indices"]

    original_correct = 0
    final_correct = 0
    corrected = 0
    regressed = 0
    accepted = []

    for row in baseline["results"]:
        original = number(row["predicted_answer"])
        gold = number(row["gold_answer"])

        old_correct = original is not None and original == gold
        original_correct += old_correct

        # The correction function does not receive the gold answer.
        candidate = guarded_correction(
            row["response"],
            row["predicted_answer"],
        )

        final = candidate if candidate is not None else original
        new_correct = final is not None and final == gold
        final_correct += new_correct

        if candidate is not None:
            corrected += int(not old_correct and new_correct)
            regressed += int(old_correct and not new_correct)

            accepted.append({
                "dataset_index": row["dataset_index"],
                "original_prediction": str(original),
                "corrected_prediction": str(candidate),
                "gold_answer": str(gold),
                "original_correct": bool(old_correct),
                "final_correct": bool(new_correct),
            })

    assert original_correct == 513
    assert final_correct == 515
    assert len(accepted) == 7
    assert corrected == 2
    assert regressed == 0

    summary = {
        "experiment": "V8 frozen arithmetic correction evaluation",
        "model": protocol["model"],
        "adapter": None,
        "dataset": protocol["dataset"],
        "dataset_sha256": protocol["dataset_sha256"],
        "protocol_sha256": sha256(PROTOCOL),
        "baseline_sha256": sha256(BASELINE),
        "correction_sha256": protocol["correction_sha256"],
        "sample_count": 1000,
        "scoring": "Finite Decimal numerical equivalence",
        "baseline_strict_correct": baseline["correct"],
        "baseline_numeric_correct": original_correct,
        "baseline_numeric_accuracy": original_correct / 1000,
        "accepted_count": len(accepted),
        "corrected": corrected,
        "regressed": regressed,
        "net_change": corrected - regressed,
        "final_correct": final_correct,
        "final_accuracy": final_correct / 1000,
        "exact_mcnemar_p": exact_mcnemar(corrected, regressed),
        "accepted_candidates": accepted,
        "limitations": [
            "GSM8K training partition; base-model pretraining exposure unknown.",
            "Inference-time post-processing, not new model training.",
            "Two additional correct answers; not statistically significant.",
            "Complete Keep/Adapt/Remove distillation not evaluated.",
        ],
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open("x", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    print("===== STEP 90 COMPLETE =====")
    print("Baseline:", original_correct, "/ 1000")
    print("V8:", final_correct, "/ 1000")
    print("Accepted:", len(accepted))
    print("Corrected:", corrected)
    print("Regressed:", regressed)
    print("Exact McNemar p:", summary["exact_mcnemar_p"])
    print("Saved:", OUTPUT)
    print("SHA256:", sha256(OUTPUT))
    print("Existing research files preserved.")


if __name__ == "__main__":
    main()
