
"""Conservative step-rewrite proposals for CPE 800.

This generates review-required candidates only.
It never automatically approves training data.
"""

import argparse
import json
import re

from collections import Counter
from decimal import Decimal
from pathlib import Path


NUMBER = re.compile(
    r"(?<![\w.])\$?-?\d[\d,]*(?:\.\d+)?(?![\w])"
)



ARITHMETIC_EQUATION = re.compile(
    r"(?<![\w.])(-?\d+(?:\.\d+)?)\s*"
    r"([+\-*/])\s*"
    r"(-?\d+(?:\.\d+)?)\s*"
    r"=\s*(-?\d+(?:\.\d+)?)(?![\w.])"
)


def simplify_verified_arithmetic(text):
    """Simplify arithmetic wording without changing numbers."""

    matches = list(ARITHMETIC_EQUATION.finditer(text))

    # Avoid ambiguous or chained equations.
    if len(matches) != 1 or text.count("=") != 1:
        return text

    match = matches[0]

    a = Decimal(match.group(1))
    b = Decimal(match.group(3))
    result = Decimal(match.group(4))
    op = match.group(2)

    correct = {
        "+": lambda: a + b == result,
        "-": lambda: a - b == result,
        "*": lambda: a * b == result,
        "/": lambda: b != 0 and a / b == result,
    }[op]()

    if not correct:
        return text

    # Reusable two-sentence arithmetic explanation.
    pattern = (
        r"First,\s+we need to determine "
        r"(?P<goal>[^.!?]+)\.\s+"
        r"We do this by performing "
        r"(?P<calculation>[^.!?]+)\.?"
    )

    found = re.fullmatch(pattern, text, re.IGNORECASE)

    if found and ARITHMETIC_EQUATION.search(
        found["calculation"]
    ):
        return (
            f"To determine {found['goal']}, calculate "
            f"{found['calculation'].rstrip('.')}."
        )

    # Reusable division explanation.
    pattern = (
        r"Next,\s+we determine "
        r"(?P<goal>[^.!?]+?) by dividing "
        r"(?P<description>[^.!?]+?), finding "
        r"(?P<calculation>[^.!?]+)\.?"
    )

    found = re.fullmatch(pattern, text, re.IGNORECASE)

    if found and ARITHMETIC_EQUATION.search(
        found["calculation"]
    ):
        return (
            f"Next, to determine {found['goal']}, "
            f"divide {found['description']}: "
            f"{found['calculation'].rstrip('.')}."
        )

    # Shorten calculation-specific filler.
    prefix = text[:match.start()]

    replacements = (
        ("We do this by performing ", "We calculate "),
        ("we begin by performing ", "we calculate "),
        ("by performing ", "by calculating "),
    )

    for old, new in replacements:
        if prefix.lower().endswith(old.lower()):
            return (
                prefix[:-len(old)]
                + new
                + text[match.start():]
            )

    return text


def propose_adaptation(original, question):
    """
    Generate a conservative proposed rewrite.

    Return:
        (proposed_text, rule_names)

    A proposal still requires semantic review.
    """

    text = original.strip()
    rules = []

    # Correct names only when the original question
    # explicitly contains the intended name.

    for typo, name in (
        ("Sonijs", "Sonja"),
        ("Saah", "Sarah"),
    ):
        if re.search(
            rf"\b{re.escape(name)}\b",
            question,
            re.IGNORECASE,
        ):
            corrected = re.sub(
                rf"\b{re.escape(typo)}\b",
                name,
                text,
            )

            if corrected != text:
                text = corrected
                rules.append(
                    "question_grounded_name"
                )

    # Context-specific spelling correction.

    corrected = re.sub(
        r"\bads(?=\s+one\s+color\s+per\s+year\b)",
        "adds",
        text,
        flags=re.IGNORECASE,
    )

    if corrected != text:
        text = corrected
        rules.append(
            "contextual_spelling"
        )

    # Context-grounded grammar correction.

    if re.search(
        r"\bSonja\b",
        question,
        re.IGNORECASE,
    ):
        corrected = re.sub(
            r"\bEveryone but Sonja spend\b",
            "Everyone except Sonja spends",
            text,
        )

        if corrected != text:
            text = corrected
            rules.append(
                "grammar_clarification"
            )

    # Clarify a buy-one-get-one-free calculation
    # only if the original question supplies
    # that promotion.

    if re.search(
        r"buy[\s-]+one[\s-]+get[\s-]+one[\s-]+free",
        question,
        re.IGNORECASE,
    ):
        match = re.fullmatch(
            r"He got (?P<total>\d+)\s*/\s*2"
            r"\s*=\s*(?P<paid>\d+)\s+paid\.?",
            text,
            re.IGNORECASE,
        )

        if (
            match
            and Decimal(match["total"]) / 2
            == Decimal(match["paid"])
        ):
            text = (
                "Under the buy-one-get-one-free "
                "promotion, only "
                f"{match['total']}/2={match['paid']} "
                "items must be paid for."
            )

            rules.append(
                "verified_promotion_explanation"
            )

    # Simplify a verbose average-temperature
    # calculation without changing its values.

    match = re.fullmatch(
        r"These temperatures were over "
        r"(?P<days>\d+) days so the "
        r"average temperature was "
        r"(?P<total>\d+)\s*/\s*"
        r"(?P<divisor>\d+)\s*=\s*"
        r"(?P<avg>\d+) degrees\.?",
        text,
        re.IGNORECASE,
    )

    if (
        match
        and match["days"] == match["divisor"]
        and int(match["divisor"]) != 0
        and (
            Decimal(match["total"])
            / Decimal(match["divisor"])
            == Decimal(match["avg"])
        )
    ):
        text = (
            "The average temperature over "
            f"{match['days']} days is "
            f"{match['total']}/{match['divisor']}"
            f"={match['avg']} degrees."
        )

        rules.append(
            "verified_average_clarification"
        )

    # Narrow rewrite for a verbose explanation
    # of doubling the previous day's study time.

    match = re.fullmatch(
        r"First, we need to determine how many "
        r"hours (?P<name>[A-Za-z]+) "
        r"studied in total\. To find this out, "
        r"we begin by performing "
        r"(?P<a>\d+)\s*\*\s*(?P<b>\d+)"
        r"\s*=\s*(?P<result>\d+) hours "
        r"spent on day two, double what "
        r"she spent on day 1\.?",
        text,
        re.IGNORECASE,
    )

    if (
        match
        and re.search(
            rf"\b{re.escape(match['name'])}\b",
            question,
            re.IGNORECASE,
        )
        and (
            "next day she doubles this amount"
            in question.lower()
        )
        and Decimal(match["b"]) == 2
        and (
            Decimal(match["a"])
            * Decimal(match["b"])
            == Decimal(match["result"])
        )
    ):
        text = (
            f"On day two, {match['name']} studied "
            "twice as long as on day 1: "
            f"{match['a']}*{match['b']}"
            f"={match['result']} hours."
        )

        rules.append(
            "verified_doubling_clarification"
        )

    # V4: General arithmetic-scaffolding adaptation.
    # Every proposal still requires semantic review.
    if not rules:
        simplified = simplify_verified_arithmetic(text)

        if simplified != text:
            text = simplified
            rules.append(
                "verified_arithmetic_scaffolding"
            )

    # Reject unchanged candidates.

    if not rules or text == original.strip():
        return None, []

    # Preserve every numeric literal.
    # This is a guard, not full semantic proof.

    original_numbers = sorted(
        NUMBER.findall(original)
    )

    proposed_numbers = sorted(
        NUMBER.findall(text)
    )

    if original_numbers != proposed_numbers:
        return None, [
            "rejected_numeric_change"
        ]

    return text, rules


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default=(
            "results/"
            "student_aware_decisions_train1024.json"
        ),
    )

    parser.add_argument(
        "--train",
        default=(
            "data/processed/"
            "gsm8k_reference_cot_train1024.jsonl"
        ),
    )

    parser.add_argument(
        "--output",
        default=(
            "results/"
            "student_aware_adaptations_train1024_v4.json"
        ),
    )

    parser.add_argument(
        "--max-samples",
        type=int,
        default=1024,
    )

    args = parser.parse_args()

    if args.max_samples <= 0:
        parser.error(
            "--max-samples must be positive"
        )

    output = Path(args.output)

    if output.exists():
        raise FileExistsError(
            f"Refusing to overwrite: {output}"
        )

    # Load existing student-aware decisions.

    with Path(args.input).open(
        encoding="utf-8"
    ) as file:
        decision_data = json.load(file)

    # Load reference questions from the existing
    # 1024-example training dataset.

    questions = {}

    with Path(args.train).open(
        encoding="utf-8"
    ) as file:

        for line in file:

            if not line.strip():
                continue

            record = json.loads(line)

            qid = int(
                record["dataset_index"]
            )

            if qid in questions:
                raise ValueError(
                    f"Duplicate question ID: {qid}"
                )

            questions[qid] = record["question"]

    counts = Counter()
    results = []

    # Generate candidate rewrites.

    for problem in decision_data[
        "results"
    ][:args.max_samples]:

        qid = int(
            problem["dataset_index"]
        )

        if qid not in questions:
            raise ValueError(
                "Question ID missing from "
                f"training data: {qid}"
            )

        adaptations = []

        for step in problem["decisions"]:

            if (
                step["action"]
                != "ADAPT_CANDIDATE"
            ):
                continue

            counts["candidates"] += 1

            proposed, rules = propose_adaptation(
                step["text"],
                questions[qid],
            )

            if proposed is None:
                counts["not_proposed"] += 1
                continue

            counts["proposals"] += 1

            for rule in rules:
                counts[rule] += 1

            adaptations.append({
                "step_index": step["step_index"],
                "original": step["text"],
                "proposed": proposed,
                "nll": step["nll"],
                "status": "REVIEW_REQUIRED",
                "rules": rules,
                "review_required": True,
            })

        results.append({
            "dataset_index": qid,
            "adaptations": adaptations,
        })

    # Preserve full proposal metadata.

    payload = {
        "experiment": "arithmetic_scaffolding_rewrites_v4",
        "source": args.input,
        "questions_processed": len(results),
        "proposals_created": counts["proposals"],
        "semantic_validation_complete": False,
        "ready_for_training": False,
        "counts": dict(counts),
        "results": results,
    }

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            payload,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print(
        "Questions processed:",
        len(results),
    )

    print(
        "ADAPT_CANDIDATE steps:",
        counts["candidates"],
    )

    print(
        "Proposed rewrites:",
        counts["proposals"],
    )

    print(
        "No proposal is approved for training"
    )

    print(
        "Output:",
        output,
    )


if __name__ == "__main__":
    main()
