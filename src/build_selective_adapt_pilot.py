
import argparse
import json
from pathlib import Path


APPROVED_FOR_PILOT = {
    (2817, 4),
    (5239, 3),
}


def load_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train",
        default="data/processed/gsm8k_reference_cot_train.jsonl",
    )

    parser.add_argument(
        "--comparisons",
        default="results/student_aware_adaptation_nll_train256_v2.json",
    )

    parser.add_argument(
        "--output",
        default="data/processed/gsm8k_selective_adapt_2step_pilot.jsonl",
    )

    args = parser.parse_args()

    comparisons = load_json(args.comparisons)

    replacements = {}

    for result in comparisons["results"]:
        key = (
            int(result["dataset_index"]),
            int(result["step_index"]),
        )

        if key not in APPROVED_FOR_PILOT:
            continue

        if float(result["delta_nll"]) >= 0:
            raise ValueError(
                f"Adaptation did not lower NLL: {key}"
            )

        if not result["adapted"].endswith(
            result["original"]
        ):
            raise ValueError(
                f"Original text not preserved: {key}"
            )

        replacements[key] = result

    if set(replacements) != APPROVED_FOR_PILOT:
        raise ValueError(
            "Missing one or more pilot adaptations."
        )

    records = []
    changed = []

    with open(args.train, encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            record = json.loads(line)
            question_id = int(record["dataset_index"])

            original_reasoning = record["reasoning"]
            original_response = record["response"]

            if not original_response.startswith(
                original_reasoning
            ):
                raise ValueError(
                    f"Response mismatch: {question_id}"
                )

            new_reasoning = original_reasoning

            for key, adaptation in replacements.items():
                if key[0] != question_id:
                    continue

                original = adaptation["original"]

                if new_reasoning.count(original) != 1:
                    raise ValueError(
                        f"Expected exactly one occurrence: {key}"
                    )

                new_reasoning = new_reasoning.replace(
                    original,
                    adaptation["adapted"],
                    1,
                )

                changed.append(key)

            if new_reasoning != original_reasoning:
                suffix = original_response[
                    len(original_reasoning):
                ]

                record["reasoning"] = new_reasoning
                record["response"] = new_reasoning + suffix
                record["source"] = (
                    "gsm8k_reference_selective_adapt_pilot"
                )

            records.append(record)

    if set(changed) != APPROVED_FOR_PILOT:
        raise ValueError(
            "Not all expected replacements occurred."
        )

    if len(records) != 256:
        raise ValueError(
            f"Expected 256 examples, got {len(records)}."
        )

    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        raise FileExistsError(
            f"Output already exists: {path}"
        )

    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record) + "\n")

    print("Selective adaptation dataset created.")
    print(f"Questions: {len(records)}")
    print(f"Adapted steps: {len(changed)}")
    print(f"Unchanged questions: {len(records) - len(changed)}")
    print(f"Output: {path}")
    print("Status: EXPERIMENTAL PILOT ONLY")


if __name__ == "__main__":
    main()
