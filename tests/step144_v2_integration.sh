	 python - <<'PY'
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

def load(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )

def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]

def sha(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()

def index(rows):
    result = {
        int(row["dataset_index"]): row
        for row in rows
    }
    assert len(result) == len(rows)
    return result

source = Path(
    "data/processed/gsm8k_reference_cot_train1024.jsonl"
)

original = index(read_jsonl(source))

evaluations = load(
    "results/kar_adaptation_nll_combined_v2.json"
)

approvals = load(
    "configs/kar_adaptation_approvals_v2.json"
)

removals = load(
    "configs/kar_removal_approvals_v1.json"
)

eval_map = {
    (
        int(row["dataset_index"]),
        int(row["step_index"])
    ): row
    for row in evaluations["results"]
}

approved = {
    (
        int(row["dataset_index"]),
        int(row["step_index"])
    ): row
    for row in approvals
}

expected_adapt = {
    (4998, 3),
    (4638, 4),
    (3208, 1),
    (2416, 2),
    (922, 2),
}

expected_remove = {(4126, 3)}

assert len(original) == 1024
assert set(approved) == expected_adapt
assert len(removals) == 1

print("===== STEP 144: V2 INTEGRATION TEST =====")

with tempfile.TemporaryDirectory(
    prefix="kar_v2_integration_"
) as folder:

    folder = Path(folder)

    output = folder / "training.jsonl"
    audit_path = folder / "audit.json"

    command = [
        sys.executable,
        "src/build_kar_training_data_v2.py",
        "--adapt-eval",
        "results/kar_adaptation_nll_combined_v2.json",
        "--approvals",
        "configs/kar_adaptation_approvals_v2.json",
        "--remove-approvals",
        "configs/kar_removal_approvals_v1.json",
        "--output",
        str(output),
        "--audit",
        str(audit_path),
        "--write",
    ]

    subprocess.run(command, check=True)

    transformed = index(read_jsonl(output))
    audit = load(audit_path)

    assert set(transformed) == set(original)

    expected_counts = {
        "KEEP": 3712,
        "ADAPT": 5,
        "REMOVE": 1,
    }

    actual_counts = audit["step_action_counts"]

    assert {
        action: actual_counts.get(action)
        for action in expected_counts
    } == expected_counts, (
        f"Action count mismatch: {actual_counts}"
    )

    assert actual_counts.get("eligible_adaptations") == 6, (
        f"Unexpected eligible adaptation count: {actual_counts}"
    )

    assert audit["changed_examples"] == 6

    # Confirm all explicitly approved adaptations.

    for key in expected_adapt:
        idx, position = key

        evaluation = eval_map[key]
        approval = approved[key]

        original_steps = original[idx][
            "reasoning"
        ].splitlines()

        assert position < len(original_steps)

        assert (
            original_steps[position - 1]
            == evaluation["original"]
        )

        assert evaluation["lower_nll"]
        assert float(evaluation["delta_nll"]) < 0

        assert (
            sha(evaluation["adapted"])
            == approval["adapted_sha256"]
        )

    # Confirm approved REMOVE targets original text.

    removal = removals[0]

    assert (
        int(removal["dataset_index"]),
        int(removal["step_index"])
    ) == (4126, 3)

    original_4126 = original[4126]["reasoning"]

    assert sha(original_4126) == (
        removal["reasoning_sha256"]
    )

    assert sha(
        original_4126.splitlines()[2]
    ) == removal["original_sha256"]

    changed_ids = set()

    for idx, old in original.items():
        new = transformed[idx]

        # No question, answer, metadata, or source changes.

        assert set(old) == set(new)

        for field in old:
            if field not in ("reasoning", "response"):
                assert old[field] == new[field], (
                    idx, field
                )

        expected_steps = old["reasoning"].splitlines()

        # Replace exactly the approved steps.

        for key in expected_adapt:
            adapt_idx, position = key

            if adapt_idx == idx:
                expected_steps[position - 1] = (
                    eval_map[key]["adapted"]
                )

        # Remove exactly one approved transition.

        if idx == 4126:
            assert expected_steps[2] == (
                "We change the writing of the equation:"
            )
            del expected_steps[2]

        expected_reasoning = "\n".join(expected_steps)

        assert new["reasoning"] == expected_reasoning, (
            f"Unexpected reasoning change: {idx}"
        )

        assert new["response"] == (
            new["reasoning"]
            + "\nFinal answer: "
            + str(new["final_answer"])
        )

        if old["reasoning"] != new["reasoning"]:
            changed_ids.add(idx)

    expected_ids = {
        4998, 4638, 3208, 2416, 922, 4126
    }

    assert changed_ids == expected_ids

    print("\n===== VERIFIED DATASET =====")
    print("Examples:", len(transformed))
    print("KEEP:", expected_counts["KEEP"])
    print("ADAPT:", expected_counts["ADAPT"])
    print("REMOVE:", expected_counts["REMOVE"])
    print("Changed IDs:", sorted(changed_ids))
    print("Unchanged examples:", 1024 - len(changed_ids))
    print("All original final answers preserved: YES")
    print("All unrelated reasoning preserved: YES")

    # Negative test: intentionally corrupt an ADAPT approval.

    print("\n===== NEGATIVE SAFETY TEST =====")

    invalid_approvals = [
        dict(item) for item in approvals
    ]

    for item in invalid_approvals:
        if int(item["dataset_index"]) == 922:
            item["adapted_sha256"] = "0" * 64

    invalid_path = folder / "bad_approvals.json"

    invalid_path.write_text(
        json.dumps(invalid_approvals),
        encoding="utf-8"
    )

    bad_output = folder / "bad_training.jsonl"
    bad_audit = folder / "bad_audit.json"

    bad_command = command.copy()

    for i, value in enumerate(bad_command):
        if value == "--approvals":
            bad_command[i + 1] = str(invalid_path)
        elif value == "--output":
            bad_command[i + 1] = str(bad_output)
        elif value == "--audit":
            bad_command[i + 1] = str(bad_audit)

    rejected = subprocess.run(
        bad_command,
        capture_output=True,
        text=True
    )

    assert rejected.returncode != 0
    assert not bad_output.exists()
    assert not bad_audit.exists()

    print("Corrupted ADAPT approval: REJECTED")
    print("Invalid training files created: 0")

print("\nSTEP 144 COMPLETE")
print("Temporary files automatically removed.")
print("Permanent training dataset unchanged.")
print("No model inference or training started.")
PY

