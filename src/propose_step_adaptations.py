
import argparse
import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path


NUM = r"-?(?:\d+(?:\.\d+)?|\.\d+)"

EQUATION = re.compile(
    rf"^\s*(?P<a>{NUM})\s*"
    rf"(?P<op>[+\-*/x×])\s*"
    rf"(?P<b>{NUM})\s*=\s*"
    rf"(?P<result>{NUM})"
    rf"(?P<tail>.*)$",
    re.IGNORECASE,
)


def propose_adaptation(text):
    match = EQUATION.fullmatch(text.strip())

    if not match:
        return None

    a = Decimal(match.group("a"))
    b = Decimal(match.group("b"))
    result = Decimal(match.group("result"))
    operator = match.group("op").lower()

    try:
        if operator == "+":
            calculated = a + b
            explanation = f"Add {a} and {b}"

        elif operator == "-":
            calculated = a - b
            explanation = f"Subtract {b} from {a}"

        elif operator in ("*", "x", "×"):
            calculated = a * b
            explanation = f"Multiply {a} by {b}"

        elif operator == "/":
            if b == 0:
                return None
            calculated = a / b
            explanation = f"Divide {a} by {b}"

        else:
            return None

    except (InvalidOperation, ZeroDivisionError):
        return None

    # Reject mathematically incorrect equations.
    if calculated != result:
        return None

    tail = match.group("tail").strip()

    # Do not rewrite steps containing further equations.
    if "=" in tail:
        return None

    tail = tail.rstrip(".").strip()

    if tail:
        # Limited grammatical normalization.
        tail = re.sub(
            r"\bare color\b",
            "are colored",
            tail,
            flags=re.IGNORECASE,
        )

        adapted = (
            f"{explanation} to get {result}. "
            f"{result} {tail}."
        )
    else:
        adapted = f"{explanation} to get {result}."

    return adapted


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="results/student_aware_decisions_pilot.json",
    )
    parser.add_argument(
        "--output",
        default="results/student_aware_adaptations_pilot.json",
    )
    parser.add_argument("--max-samples", type=int, default=3)

    args = parser.parse_args()

    with open(args.input, encoding="utf-8") as file:
        data = json.load(file)

    results = []
    proposed_count = 0
    unsupported_count = 0

    for problem in data["results"][:args.max_samples]:
        adaptations = []

        for step in problem["decisions"]:
            if step["action"] != "ADAPT_CANDIDATE":
                continue

            original = step["text"]
            candidate = propose_adaptation(original)

            if candidate is None:
                status = "UNSUPPORTED_FORMAT"
                unsupported_count += 1
            else:
                status = "ARITHMETIC_VERIFIED_REVIEW_REQUIRED"
                proposed_count += 1

            adaptations.append({
                "step_index": step["step_index"],
                "original": original,
                "proposed": candidate,
                "nll": step["nll"],
                "status": status,
                "review_required": True,
            })

            print(
                f"\nQuestion {problem['dataset_index']} "
                f"Step {step['step_index']}"
            )
            print(f"Status: {status}")
            print(f"Original: {original}")
            print(f"Proposed: {candidate}")

        results.append({
            "dataset_index": problem["dataset_index"],
            "adaptations": adaptations,
        })

    output = {
        "experiment": "arithmetic_adaptation_pilot_v1",
        "source": args.input,
        "questions_processed": len(results),
        "proposals_created": proposed_count,
        "unsupported_candidates": unsupported_count,
        "semantic_validation_complete": False,
        "ready_for_training": False,
        "results": results,
    }

    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    print("\nAdaptation pilot complete")
    print(f"Proposals created: {proposed_count}")
    print(f"Unsupported candidates: {unsupported_count}")
    print(f"Results saved to: {path}")


if __name__ == "__main__":
    main()
