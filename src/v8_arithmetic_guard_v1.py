"""V8 v1: Conservative deterministic arithmetic-answer correction.

The correction rule does not access gold answers.
Existing model weights, prompts, and predictions are unchanged.
"""

import argparse
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path

from arithmetic_verifier import (
    PATTERN,
    calculate,
    find_arithmetic_flags,
)


def number(value):
    try:
        result = Decimal(str(value).strip().replace(",", ""))
        return result if result.is_finite() else None
    except (InvalidOperation, ValueError, TypeError):
        return None


def guarded_correction(response, predicted_answer):
    """Return a replacement number or None to preserve the original."""

    original = number(predicted_answer)

    if original is None:
        return None

    flags = find_arithmetic_flags(response)

    # Exactly the same rule as Steps 82 and 83.
    if len(flags) != 1:
        return None

    matches = [
        match
        for match in PATTERN.finditer(response)
        if match.group(0) == flags[0]["equation"]
    ]

    if len(matches) != 1:
        return None

    match = matches[0]

    try:
        calculated = calculate(match.group("lhs"))
        stated = calculate(match.group("rhs"))

        if (
            calculated.is_finite()
            and stated.is_finite()
            and stated == original
            and calculated != original
            and calculated >= 0
            and calculated == calculated.to_integral_value()
        ):
            return calculated

    except (
        ValueError,
        SyntaxError,
        ArithmeticError,
        InvalidOperation,
    ):
        pass

    return None


def audit(path):
    data = json.loads(
        Path(path).read_text(encoding="utf-8")
    )

    assert data["adapter"] is None

    baseline = 0
    final = 0
    accepted = 0
    corrected = 0
    regressed = 0

    for row in data["results"]:
        original = number(row["predicted_answer"])
        gold = number(row["gold_answer"])

        old_correct = original is not None and original == gold
        baseline += old_correct

        candidate = guarded_correction(
            row["response"],
            row["predicted_answer"],
        )

        if candidate is not None:
            accepted += 1

        final_answer = (
            candidate if candidate is not None else original
        )

        new_correct = (
            final_answer is not None and final_answer == gold
        )
        final += new_correct

        if candidate is not None:
            corrected += not old_correct and new_correct
            regressed += old_correct and not new_correct

    return {
        "sample_count": len(data["results"]),
        "baseline_correct": baseline,
        "accepted": accepted,
        "corrected": corrected,
        "regressed": regressed,
        "final_correct": final,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--audit-existing",
        action="store_true",
        help="Check frozen rule against previous exploratory results.",
    )

    args = parser.parse_args()

    if not args.audit_existing:
        parser.error("Use --audit-existing for retrospective verification.")

    cases = [
        (
            "Development",
            "results/gsm8k_dev500_v2_original_qwen.json",
            (500, 265, 4, 1, 0, 266),
        ),
        (
            "V7",
            "results/gsm8k_v7_heldout1000_original_qwen.json",
            (1000, 520, 5, 2, 0, 522),
        ),
    ]

    print("===== STEP 84: FROZEN V8 RULE VERIFICATION =====")

    for name, path, expected in cases:
        result = audit(path)

        actual = tuple(result[key] for key in (
            "sample_count",
            "baseline_correct",
            "accepted",
            "corrected",
            "regressed",
            "final_correct",
        ))

        assert actual == expected, (
            f"{name} mismatch: {actual} != {expected}"
        )

        print(f"\n{name}:")
        print("Questions:", result["sample_count"])
        print("Original correct:", result["baseline_correct"])
        print("Accepted:", result["accepted"])
        print("Corrected:", result["corrected"])
        print("Regressed:", result["regressed"])
        print("Final correct:", result["final_correct"])
        print("Verification: PASSED")

    print("\nSTEP 84 COMPLETE")
    print("Frozen correction rule matches previous pilot results.")
    print("No research files modified by the audit.")


if __name__ == "__main__":
    main()
