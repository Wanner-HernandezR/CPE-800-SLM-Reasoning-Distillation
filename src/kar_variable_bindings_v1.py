"""Conservative numerical variable-assignment extraction.

Extracts candidate values from explicit assignments.
Does not establish full reasoning correctness.
"""

import json
import re
from collections import Counter
from pathlib import Path

from kar_equation_validator_v1 import equation_values


NUM = r"\d[\d,]*(?:\.\d+)?"

EXPR = rf"{NUM}(?:\s*[+\-*/]\s*{NUM})*"

ASSIGNMENT = re.compile(
    rf"(?<![A-Za-z0-9_])"
    rf"(?P<var>[A-Za-z])\s*=\s*\$?"
    rf"(?P<rhs>{EXPR})"
    rf"(?:\s*=\s*\$?(?P<check>{NUM}))?"
)

DECLARATION = re.compile(
    r"\blet(?:'s)?(?:\s+say)?\s+"
    r"([A-Za-z])\s+(?:be|represent)\b",
    re.IGNORECASE
)


def extract_assignments(step, variable):
    """Return explicit numerical assignment candidates."""

    found = []

    for match in ASSIGNMENT.finditer(step):

        if match.group("var").lower() != variable.lower():
            continue

        prefix = step[:match.start()].rstrip()
        suffix = step[match.end():].lstrip()

        # Reject an expression such as 22 - x = 16
        # or 2*k = 78.
        if prefix and prefix[-1] in "+-*/0123456789.(":
            continue

        # Reject partial expressions and percentages.
        if suffix.startswith(
            ("+", "-", "*", "/", "%", ",")
        ):
            continue

        # Accept sentence-ending periods, such as x=$6.
        # Continue rejecting incomplete decimal fragments.
        if re.match(r"^\.\d", suffix):
            continue

        expression = match.group("rhs").replace(",", "")

        try:
            values = equation_values(
                "0=" + expression,
                match.group("var"),
                0
            )
            value = values[1]

            check = match.group("check")

            if check is not None:
                expected = equation_values(
                    "0=" + check.replace(",", ""),
                    match.group("var"),
                    0
                )[1]

                if value != expected:
                    found.append({
                        "status": "CONFLICT",
                        "expression": match.group(0),
                        "detail": "Numerical equality mismatch",
                    })
                    continue

            found.append({
                "status": "CANDIDATE",
                "expression": match.group(0),
                "value": str(value),
            })

        except (
            ValueError,
            ArithmeticError,
            ZeroDivisionError
        ):
            continue

    return found


def audit_problem(record):
    declarations = []

    steps = record["reasoning"].splitlines()

    for step in steps:
        declarations.extend(
            m.group(1)
            for m in DECLARATION.finditer(step)
        )

    unique = {}

    for variable in declarations:
        unique.setdefault(variable.lower(), variable)

    results = []

    for variable in unique.values():
        evidence = []

        for number, step in enumerate(steps, 1):
            for item in extract_assignments(step, variable):
                evidence.append({
                    "step_index": number,
                    **item
                })

        values = {
            item["value"]
            for item in evidence
            if item["status"] == "CANDIDATE"
        }

        if any(
            item["status"] == "CONFLICT"
            for item in evidence
        ):
            status = "CONFLICT"

        elif not values:
            status = "UNRESOLVED"

        elif len(values) > 1:
            status = "CONFLICT"

        else:
            status = "CANDIDATE"

        results.append({
            "variable": variable,
            "status": status,
            "value": (
                next(iter(values))
                if status == "CANDIDATE"
                else None
            ),
            "evidence": evidence,
        })

    return results


def main():
    path = Path(
        "data/processed/"
        "gsm8k_reference_cot_train1024.jsonl"
    )

    records = [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    assert len(records) == 1024

    counts = Counter()

    print("===== STEP 122: VARIABLE-BINDING AUDIT =====")

    for record in records:
        bindings = audit_problem(record)

        if not bindings:
            continue

        print(
            "\nDataset:",
            record["dataset_index"],
            "| Final answer:",
            record["final_answer"]
        )

        for binding in bindings:
            counts[binding["status"]] += 1

            print(
                " Variable:",
                binding["variable"],
                "| Status:",
                binding["status"],
                "| Candidate value:",
                binding["value"]
            )

            for evidence in binding["evidence"]:
                print(
                    "  Step",
                    evidence["step_index"],
                    "|",
                    evidence["expression"]
                )

    print("\n===== SUMMARY =====")

    for status in (
        "CANDIDATE",
        "UNRESOLVED",
        "CONFLICT"
    ):
        print(status + ":", counts[status])

    print("\nSTEP 122 COMPLETE")
    print("No training or result files modified.")


if __name__ == "__main__":
    main()
