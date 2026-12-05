"""Reproduce V7 numerical-equivalence secondary analysis."""

import hashlib
import json
from decimal import Decimal, InvalidOperation
from math import comb
from pathlib import Path

ROOT = Path("results")
OUTPUT = ROOT / "gsm8k_v7_numeric_audit_v1.json"


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def equal_numeric(pred, gold):
    if pred is None or gold is None:
        return False
    try:
        p = Decimal(str(pred).strip().replace(",", ""))
        g = Decimal(str(gold).strip().replace(",", ""))
        return p.is_finite() and g.is_finite() and p == g
    except (InvalidOperation, ValueError):
        return False


def mcnemar(b, c):
    n = b + c
    if not n:
        return 1.0
    return min(
        1.0,
        2 * sum(comb(n, i) for i in range(min(b, c) + 1))
        / (2 ** n)
    )


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing overwrite: {OUTPUT}")

    files = {
        "Original": ROOT / "gsm8k_v7_heldout1000_original_qwen.json",
        "V7A": ROOT / "gsm8k_v7a_verifier_prioritized_100.json",
        "V7B": ROOT / "gsm8k_v7b_random_100.json",
    }

    plan_path = Path("configs/v7_retry_selection_v1.json")
    protocol_path = Path("configs/v7_protocol_v1.json")
    plan = load(plan_path)

    assert plan["protocol_sha256"] == sha256(protocol_path)
    assert plan["baseline_sha256"] == sha256(files["Original"])

    data = {name: load(path) for name, path in files.items()}
    rows = {
        name: {
            int(row["dataset_index"]): row
            for row in result["results"]
        }
        for name, result in data.items()
    }

    ids = set(rows["Original"])
    assert len(ids) == 1000
    assert all(set(group) == ids for group in rows.values())

    normalized = {}
    metrics = {}

    for name, group in rows.items():
        normalized[name] = {}
        false_negatives = 0
        strict_correct = 0

        for idx, row in group.items():
            gold = row["gold_answer"]
            assert gold == rows["Original"][idx]["gold_answer"]

            prediction = (
                row["predicted_answer"]
                if name == "Original"
                else row["final_prediction"]
            )

            numerical = equal_numeric(prediction, gold)
            strict = bool(row["correct"])

            normalized[name][idx] = numerical
            strict_correct += strict
            false_negatives += numerical and not strict

        count = sum(normalized[name].values())

        metrics[name] = {
            "strict_correct": strict_correct,
            "numeric_correct": count,
            "numeric_accuracy": count / 1000,
            "strict_false_negatives": false_negatives,
        }

    for name in ("V7A", "V7B"):
        selected = [
            idx for idx, row in rows[name].items()
            if row["retry_attempted"]
        ]
        assert len(selected) == 100

        corrected = sum(
            not normalized["Original"][idx]
            and normalized[name][idx]
            for idx in selected
        )
        regressed = sum(
            normalized["Original"][idx]
            and not normalized[name][idx]
            for idx in selected
        )

        metrics[name].update({
            "retry_count": len(selected),
            "corrected": corrected,
            "regressed": regressed,
            "net_change": corrected - regressed,
            "mcnemar_vs_baseline": mcnemar(corrected, regressed),
        })

    a_only = sum(
        normalized["V7A"][idx] and not normalized["V7B"][idx]
        for idx in ids
    )
    b_only = sum(
        normalized["V7B"][idx] and not normalized["V7A"][idx]
        for idx in ids
    )

    flagged = set(map(int, plan["flagged_indices"]))
    flagged_errors = sum(
        not normalized["Original"][idx] for idx in flagged
    )
    total_errors = 1000 - metrics["Original"]["numeric_correct"]

    assert [
        metrics[name]["numeric_correct"]
        for name in ("Original", "V7A", "V7B")
    ] == [520, 493, 474]

    assert [
        metrics[name]["strict_false_negatives"]
        for name in ("Original", "V7A", "V7B")
    ] == [19, 18, 18]

    summary = {
        "analysis": "V7 numerical-equivalence secondary scoring",
        "scoring": "Exact equality of finite Decimal values",
        "dataset_sha256": plan["dataset_sha256"],
        "protocol_sha256": sha256(protocol_path),
        "selection_plan_sha256": sha256(plan_path),
        "source_file_sha256": {
            name: sha256(path) for name, path in files.items()
        },
        "metrics": metrics,
        "v7a_only_correct": a_only,
        "v7b_only_correct": b_only,
        "mcnemar_v7a_vs_v7b": mcnemar(a_only, b_only),
        "verifier": {
            "flagged": len(flagged),
            "flagged_errors": flagged_errors,
            "baseline_errors": total_errors,
            "precision": flagged_errors / len(flagged),
            "recall": flagged_errors / total_errors,
        },
        "notes": [
            "Secondary analysis; original frozen scores unchanged.",
            "Uses project-held-out GSM8K training questions.",
            "No inference or retraining performed.",
            "No claim of improvement over the original model."
        ],
    }

    with OUTPUT.open("x", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    print("\n===== STEP 71 COMPLETE =====")
    for name in ("Original", "V7A", "V7B"):
        item = metrics[name]
        print(
            f"{name}: {item['numeric_correct']}/1000 "
            f"= {item['numeric_accuracy']:.2%}"
        )

    print(
        "V7A vs V7B McNemar p:",
        f"{summary['mcnemar_v7a_vs_v7b']:.8f}"
    )
    print("Saved:", OUTPUT)
    print("Previous research files preserved.")


if __name__ == "__main__":
    main()
