
import argparse
import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path


NUMBER = r"-?(?:\d[\d,]*(?:\.\d+)?|\.\d+)\s*%?"

NUMBER_RE = re.compile(
    r"(?<![\w.])" + NUMBER
)

RESULT_RE = re.compile(
    r"=\s*(?:\\?\$)?\s*(" + NUMBER + r")"
)


def normalize_number(raw):
    raw = raw.strip().replace(" ", "").replace(",", "")
    is_percent = raw.endswith("%")

    if is_percent:
        raw = raw[:-1]

    try:
        value = Decimal(raw)

        if is_percent:
            value /= 100

        value = format(value, "f")

        if "." in value:
            value = value.rstrip("0").rstrip(".")

        return value

    except InvalidOperation:
        return None


def numbers_in_text(text):
    values = set()

    for match in NUMBER_RE.finditer(text):
        value = normalize_number(match.group(0))

        if value is not None:
            values.add(value)

    return values


def produced_value(text):
    pattern = (
        r"(?:=|\bequals?\b)\s*(?:\\?\$)?\s*"
        r"(-?(?:\d[\d,]*(?:\.\d+)?|\.\d+)%?)"
    )

    matches = list(
        re.finditer(pattern, text, re.IGNORECASE)
    )

    for match in reversed(matches):
        remaining = text[match.end():]

        # Reject incomplete expressions such as:
        # 2m=215-55, m=160/2, or 7+x=2*x.
        if re.match(r"\s*[+\-*/^]", remaining):
            continue

        # Reject partial numeric matches.
        if re.match(r"(?:\d|,\d|\.\d)", remaining):
            continue

        return normalize_number(match.group(1))

    return None



def analyze_problem(problem):
    steps = problem["steps"]
    question_numbers = numbers_in_text(problem["question"])

    outputs = [
        produced_value(step["text"])
        for step in steps
    ]

    edges = []
    analyzed_steps = []

    for target_idx, step in enumerate(steps):
        text = step["text"]
        dependencies = []

        matches = list(
            re.finditer(
                r"=|\bequals?\b",
                text,
                re.IGNORECASE,
            )
        )

        if matches:
            # Use text preceding the final equality.
            expression = text[:matches[-1].start()]
            inputs = numbers_in_text(expression)

            for source_idx in range(target_idx):
                value = outputs[source_idx]

                if value is not None and value in inputs:
                    source_step = steps[source_idx]["step_index"]
                    target_step = step["step_index"]

                    dependencies.append(source_step)

                    edges.append({
                        "from_step": source_step,
                        "to_step": target_step,
                        "reused_value": value,
                        "also_in_question": (
                            value in question_numbers
                        ),
                    })

        analyzed_steps.append({
            "step_index": step["step_index"],
            "text": text,
            "nll": step["nll"],
            "produced_value": outputs[target_idx],
            "candidate_dependencies": dependencies,
        })

    return {
        "dataset_index": problem["dataset_index"],
        "question": problem["question"],
        "steps": analyzed_steps,
        "candidate_edges": edges,
    }



def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="results/gsm8k_reference_step_nll_train256.json",
    )
    parser.add_argument(
        "--output",
        default="results/gsm8k_dependency_candidates_pilot.json",
    )
    parser.add_argument("--max-samples", type=int, default=3)

    args = parser.parse_args()

    if args.max_samples < 1:
        parser.error("--max-samples must be positive")

    with open(args.input, "r", encoding="utf-8") as file:
        data = json.load(file)

    results = []

    for problem in data["results"][:args.max_samples]:
        analyzed = analyze_problem(problem)
        results.append(analyzed)

        print(
            f"\nQuestion {analyzed['dataset_index']}: "
            f"{len(analyzed['candidate_edges'])} "
            "candidate dependencies"
        )

        for edge in analyzed["candidate_edges"]:
            print(
                f"  Step {edge['from_step']} -> "
                f"Step {edge['to_step']} "
                f"(value: {edge['reused_value']})"
                + (
                    " [also in question]"
                    if edge["also_in_question"]
                    else ""
                )
            )

    output = {
        "experiment": "step_dependency_candidates_pilot",
        "method": "numeric_value_reuse",
        "automatically_validated": False,
        "processed": len(results),
        "results": results,
    }

    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    print(f"\nDependency candidates saved to: {path}")


if __name__ == "__main__":
    main()
