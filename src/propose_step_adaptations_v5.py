#!/usr/bin/env python3
"""Student-aware adaptation candidate generator V5.

Produces unapproved arithmetic-language rewrites.
Does not verify word-problem semantics or model accuracy.
"""

import argparse
import copy
import json
import re

from collections import Counter
from decimal import Decimal
from fractions import Fraction
from pathlib import Path


NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"

ARITH = re.compile(
    rf"(?<![\w.,/%+\-*/×÷=])"
    rf"(?P<whole>"
    rf"(?P<a>\$?{NUM})\s*"
    rf"(?P<op>[+\-*/x×÷])\s*"
    rf"(?P<b>\$?{NUM})\s*=\s*"
    rf"(?P<c>\$?{NUM})"
    rf")"
    rf"(?![\w,/%+\-*/×÷=])"
)

WORDS = {
    "+": "plus",
    "-": "minus",
    "*": "multiplied by",
    "x": "multiplied by",
    "×": "multiplied by",
    "/": "divided by",
    "÷": "divided by",
}

INTRO_PATTERNS = [
    (
        re.compile(
            r"^First, we need to determine "
            r"(?P<goal>.+?)\. "
            r"We do this by performing (?P<calc>.+)$",
            re.I,
        ),
        lambda m: (
            f"To determine {m['goal']}, "
            f"calculate {m['calc']}"
        ),
    ),
    (
        re.compile(
            r"^First, we need to determine "
            r"(?P<goal>.+?)\. "
            r"To find this out, we begin by performing "
            r"(?P<calc>.+)$",
            re.I,
        ),
        lambda m: (
            f"To determine {m['goal']}, "
            f"calculate {m['calc']}"
        ),
    ),
    (
        re.compile(
            r"^First, we need to determine "
            r"(?P<goal>.+?) which we find by "
            r"(?P<method>.+?), performing "
            r"(?P<calc>.+)$",
            re.I,
        ),
        lambda m: (
            f"Determine {m['goal']} by "
            f"{m['method']}: {m['calc']}"
        ),
    ),
    (
        re.compile(
            r"^We need to (?P<goal>.+?) "
            r"so (?P<calc>.+)$",
            re.I,
        ),
        lambda m: (
            f"To {m['goal']}, calculate {m['calc']}"
        ),
    ),
    (
        re.compile(
            r"^We need to calculate "
            r"(?P<goal>.+?) or (?P<calc>.+)$",
            re.I,
        ),
        lambda m: (
            f"To calculate {m['goal']}, "
            f"use {m['calc']}"
        ),
    ),
]


def read_json(filename):
    return json.loads(
        Path(filename).read_text(encoding="utf-8")
    )


def numeric_value(text):
    return Fraction(
        Decimal(
            text.replace("$", "").replace(",", "")
        )
    )


def verified_arithmetic(match):
    a = numeric_value(match.group("a"))
    b = numeric_value(match.group("b"))
    c = numeric_value(match.group("c"))
    op = match.group("op")

    if op == "+":
        result = a + b
    elif op == "-":
        result = a - b
    elif op in ("*", "x", "×"):
        result = a * b
    elif op in ("/", "÷"):
        if b == 0:
            return False
        result = a / b
    else:
        return False

    return result == c


def propose(original):
    # Simplify selected verbose introductions while
    # preserving the numerical expressions.
    for pattern, rewrite in INTRO_PATTERNS:
        match = pattern.fullmatch(original)

        if not match:
            continue

        proposed = rewrite(match)

        old_numbers = re.findall(
            r"\d+(?:[.,]\d+)?", original
        )

        new_numbers = re.findall(
            r"\d+(?:[.,]\d+)?", proposed
        )

        if (
            proposed != original
            and old_numbers == new_numbers
        ):
            return (
                proposed,
                "concise_arithmetic_explanation",
            )

    # Verbalize exactly one verified binary
    # numerical arithmetic expression.
    matches = []

    for match in ARITH.finditer(original):
        before = original[:match.start()].rstrip()
        after = original[match.end():].lstrip()

        # Avoid transforming part of a chained equation.
        if before.endswith("=") or after.startswith("="):
            continue

        # Avoid partial decimal matches.
        if re.match(r"^\.\d", after):
            continue

        if verified_arithmetic(match):
            matches.append(match)

    if len(matches) != 1:
        return None

    match = matches[0]

    replacement = (
        match.group("a")
        + " "
        + WORDS[match.group("op")]
        + " "
        + match.group("b")
        + " = "
        + match.group("c")
    )

    proposed = (
        original[:match.start()]
        + replacement
        + original[match.end():]
    )

    if proposed == original:
        return None

    return (
        proposed,
        "verified_binary_arithmetic_verbalization",
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--decisions",
        default=(
            "results/"
            "student_aware_decisions_train1024.json"
        ),
    )

    parser.add_argument(
        "--prior",
        default=(
            "results/"
            "student_aware_adaptations_train1024_v4.json"
        ),
    )

    parser.add_argument(
        "--output",
        default=(
            "results/"
            "student_aware_adaptations_train1024_v5.json"
        ),
    )

    parser.add_argument(
        "--write",
        action="store_true",
    )

    args = parser.parse_args()

    decisions = read_json(args.decisions)
    prior = read_json(args.prior)

    decision_rows = decisions["results"]

    prior_by_id = {
        int(row["dataset_index"]): row
        for row in prior["results"]
    }

    assert len(decision_rows) == 1024
    assert len(prior_by_id) == 1024

    counts = Counter()
    results = []
    samples = []

    for question in decision_rows:
        idx = int(question["dataset_index"])

        assert idx in prior_by_id

        row = copy.deepcopy(prior_by_id[idx])

        saved = row.get("adaptations", [])

        steps = {
            int(step["step_index"]): step
            for step in question["decisions"]
        }

        existing = set()

        for adaptation in saved:
            position = int(adaptation["step_index"])

            assert position not in existing
            assert steps[position]["text"] == adaptation["original"]
            assert (
                steps[position]["action"]
                == "ADAPT_CANDIDATE"
            )

            existing.add(position)

        counts["prior_proposals"] += len(existing)

        for position, step in steps.items():
            if step["action"] != "ADAPT_CANDIDATE":
                continue

            if position in existing:
                continue

            candidate = propose(step["text"])

            if candidate is None:
                continue

            proposed, rule = candidate

            adaptation = {
                "step_index": position,
                "original": step["text"],
                "proposed": proposed,
                "nll": step["nll"],
                "status": "REVIEW_REQUIRED",
                "rules": [rule],
            }

            saved.append(adaptation)
            counts[rule] += 1

            if len(samples) < 12:
                samples.append(
                    (idx, position, adaptation)
                )

        row["adaptations"] = saved
        results.append(row)

    counts["total_proposals"] = sum(
        len(row["adaptations"])
        for row in results
    )

    payload = {
        "experiment": "student_aware_adaptations_v5",
        "source": args.decisions,
        "prior_source": args.prior,
        "questions_processed": len(results),
        "proposals_created": counts["total_proposals"],
        "semantic_validation_complete": False,
        "ready_for_training": False,
        "counts": dict(counts),
        "results": results,
    }

    print("===== STEP 129: V5 PROPOSAL PREVIEW =====")

    print("Questions:", len(results))

    for key, value in sorted(counts.items()):
        print(f"{key}: {value}")

    print("\n===== NEW PROPOSAL SAMPLES =====")

    for idx, position, adaptation in samples:
        print("\n" + "-" * 60)
        print("Dataset:", idx)
        print("Step:", position)
        print("Rules:", adaptation["rules"])
        print("Original:", adaptation["original"])
        print("Proposed:", adaptation["proposed"])

    if args.write:
        output = Path(args.output)

        # Exclusive creation: never overwrite
        # an existing experiment file.
        with output.open("x", encoding="utf-8") as file:
            json.dump(
                payload,
                file,
                indent=2,
                ensure_ascii=False,
            )
            file.write("\n")

        print("\nSaved new proposals:", output)
    else:
        print("\nPREVIEW ONLY")
        print("No result files modified.")
        print("No proposals approved for training.")


if __name__ == "__main__":
    main()
