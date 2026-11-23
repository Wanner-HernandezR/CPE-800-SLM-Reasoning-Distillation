
import argparse
import json
import math
from collections import Counter
from pathlib import Path


def percentile(values, percentage):
    values = sorted(values)
    position = (len(values) - 1) * percentage / 100

    lower = math.floor(position)
    upper = math.ceil(position)
    fraction = position - lower

    return (
        values[lower] * (1 - fraction)
        + values[upper] * fraction
    )


def candidate_ancestors(steps, edges):
    valid_ids = {int(s["step_index"]) for s in steps}
    final_step = max(valid_ids)

    parents = {}

    for edge in edges:
        source = int(edge["from_step"])
        target = int(edge["to_step"])

        if (
            source not in valid_ids
            or target not in valid_ids
            or source >= target
        ):
            raise ValueError("Invalid dependency edge")

        parents.setdefault(target, set()).add(source)

    connected = {final_step}
    pending = [final_step]

    while pending:
        target = pending.pop()

        for source in parents.get(target, set()):
            if source not in connected:
                connected.add(source)
                pending.append(source)

    return connected, final_step


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--nll",
        default="results/gsm8k_reference_step_nll_train256.json",
    )
    parser.add_argument(
        "--dependencies",
        default="results/gsm8k_dependency_candidates_train256_v2.json",
    )
    parser.add_argument(
        "--output",
        default="results/student_aware_decisions_pilot.json",
    )
    parser.add_argument("--max-samples", type=int, default=3)
    args = parser.parse_args()

    with open(args.nll, encoding="utf-8") as file:
        nll_data = json.load(file)

    with open(args.dependencies, encoding="utf-8") as file:
        dependency_data = json.load(file)

    nll_records = nll_data["results"]
    dependency_records = dependency_data["results"]

    dependencies_by_id = {
        int(p["dataset_index"]): p
        for p in dependency_records
    }

    if len(dependencies_by_id) != len(dependency_records):
        raise ValueError("Duplicate dependency dataset IDs")

    nll_ids = [int(p["dataset_index"]) for p in nll_records]

    if (
        len(set(nll_ids)) != len(nll_ids)
        or set(nll_ids) != set(dependencies_by_id)
    ):
        raise ValueError("NLL and dependency datasets do not match")

    if not 1 <= args.max_samples <= len(nll_records):
        parser.error("--max-samples is outside dataset range")

    all_scores = [
        float(step["nll"])
        for problem in nll_records
        for step in problem["steps"]
    ]

    if not all(math.isfinite(s) for s in all_scores):
        raise ValueError("Invalid NLL score")

    # Fixed pilot policy: 75th percentile of training NLL.
    threshold = percentile(all_scores, 75)

    results = []
    counts = Counter()

    for problem in nll_records[:args.max_samples]:
        problem_id = int(problem["dataset_index"])
        dependency = dependencies_by_id[problem_id]

        steps = problem["steps"]
        dependency_steps = dependency["steps"]

        if len(steps) != len(dependency_steps):
            raise ValueError(f"Step count mismatch: {problem_id}")

        for original, analyzed in zip(steps, dependency_steps):
            if (
                original["step_index"] != analyzed["step_index"]
                or original["text"] != analyzed["text"]
            ):
                raise ValueError(
                    f"Step mismatch: {problem_id}"
                )

        connected, final_step = candidate_ancestors(
            steps,
            dependency["candidate_edges"],
        )

        decisions = []

        for step in steps:
            index = int(step["step_index"])
            score = float(step["nll"])
            high_nll = score >= threshold

            if index == final_step:
                relationship = "final_step"
            elif index in connected:
                relationship = "candidate_ancestor"
            else:
                relationship = "unverified"

            if high_nll and relationship != "unverified":
                action = "ADAPT_CANDIDATE"
            elif relationship == "unverified":
                action = "KEEP_REVIEW"
            else:
                action = "KEEP"

            counts[action] += 1

            decisions.append({
                "step_index": index,
                "text": step["text"],
                "nll": score,
                "high_nll": high_nll,
                "relationship": relationship,
                "action": action,
            })

        results.append({
            "dataset_index": problem_id,
            "question": problem["question"],
            "final_answer": problem["final_answer"],
            "decisions": decisions,
        })

    output = {
        "experiment": "student_aware_decision_pilot_v1",
        "nll_source": args.nll,
        "dependency_source": args.dependencies,
        "threshold_method": "training_step_nll_p75",
        "nll_threshold": threshold,
        "dependency_status": "unverified_candidates",
        "modifies_reasoning": False,
        "automatic_removal": False,
        "questions_processed": len(results),
        "action_counts": dict(counts),
        "results": results,
    }

    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    print(f"NLL threshold (75th percentile): {threshold:.4f}")
    print(f"Questions processed: {len(results)}")

    for action in ["KEEP", "ADAPT_CANDIDATE", "KEEP_REVIEW"]:
        print(f"{action}: {counts[action]}")

    print(f"Results saved to: {path}")


if __name__ == "__main__":
    main()
