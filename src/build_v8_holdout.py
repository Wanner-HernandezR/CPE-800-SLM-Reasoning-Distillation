"""Build reproducible project-held-out V8 evaluation data.

Does not modify previous datasets or experimental results.
"""

import csv
import hashlib
import json
import random
from pathlib import Path

from datasets import load_dataset
from build_v7_dataset import normalize, collect_questions

SEED = 20261205
COUNT = 1000

OLD_MANIFEST = Path(
    "configs/gsm8k_dataset_manifest_v2.json"
)
V7_MANIFEST = Path(
    "configs/gsm8k_v7_heldout1000_manifest_v1.json"
)
V7_DATA = Path(
    "data/processed/gsm8k_v7_heldout1000_v1.jsonl"
)

DATA_OUT = Path(
    "data/processed/gsm8k_v8_holdout1000_v1.jsonl"
)
MANIFEST_OUT = Path(
    "configs/gsm8k_v8_holdout1000_manifest_v1.json"
)
PROTOCOL_OUT = Path(
    "configs/v8_protocol_v1.json"
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    for output in (DATA_OUT, MANIFEST_OUT, PROTOCOL_OUT):
        if output.exists():
            raise FileExistsError(
                f"Refusing to overwrite: {output}"
            )

    old = json.loads(
        OLD_MANIFEST.read_text(encoding="utf-8")
    )
    v7 = json.loads(
        V7_MANIFEST.read_text(encoding="utf-8")
    )

    assert sha256(V7_DATA) == v7["sha256"]

    used = set()

    for info in old["datasets"].values():
        indices = set(map(int, info["source_indices"]))
        assert not used.intersection(indices)
        used.update(indices)

        path = Path(info["path"])
        assert sha256(path) == info["sha256"]

    assert len(used) == 2124

    v7_ids = set(map(int, v7["source_indices"]))
    assert len(v7_ids) == 1000
    assert not used.intersection(v7_ids)

    used.update(v7_ids)
    assert len(used) == 3124

    historical_questions = set()

    for path in sorted(
        Path("data/processed").glob("*.jsonl")
    ):
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    collect_questions(
                        json.loads(line),
                        historical_questions
                    )

    for path in sorted(Path("results").rglob("*.json")):
        collect_questions(
            json.loads(path.read_text(encoding="utf-8")),
            historical_questions
        )

    for path in sorted(Path("results").rglob("*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    collect_questions(
                        json.loads(line),
                        historical_questions
                    )

    for path in sorted(Path("results").rglob("*.csv")):
        with path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                question = row.get("question")
                if question:
                    historical_questions.add(normalize(question))

    revision = old["dataset_revision"]

    dataset = load_dataset(
        "openai/gsm8k",
        "main",
        split="train",
        revision=revision
    )

    assert len(dataset) == 7473

    eligible = []
    eligible_texts = set()

    for idx, row in enumerate(dataset):
        question = normalize(row["question"])

        if idx in used:
            continue

        if question in historical_questions:
            continue

        if question in eligible_texts:
            continue

        eligible.append(idx)
        eligible_texts.add(question)

    print("Available after exclusions:", len(eligible))
    assert len(eligible) >= COUNT

    selected = random.Random(SEED).sample(
        sorted(eligible), COUNT
    )

    assert len(set(selected)) == COUNT
    assert not set(selected).intersection(used)

    rows = []

    for idx in selected:
        example = dataset[idx]
        answer = example["answer"].rsplit("####", 1)[1]
        answer = answer.strip().replace(",", "")

        rows.append({
            "source": "openai/gsm8k/main/train",
            "dataset_index": idx,
            "question": example["question"],
            "final_answer": answer
        })

    content = "".join(
        json.dumps(row, ensure_ascii=False) + "\n"
        for row in rows
    ).encode("utf-8")

    dataset_sha = hashlib.sha256(content).hexdigest()

    manifest = {
        "experiment": "V8 project-held-out evaluation",
        "source_dataset": "openai/gsm8k",
        "configuration": "main",
        "source_split": "train",
        "upstream_revision": revision,
        "selection_seed": SEED,
        "selection_method": (
            "random.Random(seed).sample(sorted(eligible), count)"
        ),
        "previous_project_indices_excluded": len(used),
        "eligible_pool_size": len(eligible),
        "sample_count": COUNT,
        "source_indices": selected,
        "dataset_file": str(DATA_OUT),
        "sha256": dataset_sha
    }

    protocol = {
        "experiment": "V8 conservative arithmetic correction",
        "status": "Frozen before V8 evaluation",
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "adapter": None,
        "dataset": str(DATA_OUT),
        "dataset_sha256": dataset_sha,
        "sample_count": COUNT,
        "selection_seed": SEED,
        "baseline_evaluator": "src/evaluate_validation.py",
        "do_sample": False,
        "max_new_tokens": 512,
        "answer_extractor": "evaluate_base.extract_model_answer",
        "primary_scoring": (
            "Exact equality of finite Decimal numbers "
            "after removing thousands separators"
        ),
        "missing_predictions": "Incorrect",
        "manual_score_changes": False,
        "correction_algorithm": "src/v8_arithmetic_guard_v1.py",
        "correction_sha256": sha256(
            Path("src/v8_arithmetic_guard_v1.py")
        ),
        "verifier_sha256": sha256(
            Path("src/arithmetic_verifier.py")
        ),
        "evaluator_sha256": sha256(
            Path("src/evaluate_validation.py")
        ),
        "extractor_source_sha256": sha256(
            Path("src/evaluate_base.py")
        ),
        "selection_uses_gold_answers": False,
        "correction_uses_gold_answers": False,
        "notes": [
            "The correction algorithm must remain unchanged.",
            "Compare baseline and corrected results on identical questions.",
            "Gold answers are used for evaluation only.",
            "No new model training.",
            "Training-partition examples; pretraining exposure unknown.",
            "No guarantee of improvement."
        ]
    }

    DATA_OUT.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_OUT.parent.mkdir(parents=True, exist_ok=True)

    with DATA_OUT.open("xb") as f:
        f.write(content)

    with MANIFEST_OUT.open("x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    with PROTOCOL_OUT.open("x", encoding="utf-8") as f:
        json.dump(protocol, f, indent=2)
        f.write("\n")

    print("\n===== STEP 86 COMPLETE =====")
    print("Selected new questions:", COUNT)
    print("Previously allocated indices excluded:", len(used))
    print("Historical question overlaps: 0")
    print("Dataset SHA256:", dataset_sha)
    print("Frozen V8 SHA256:", protocol["correction_sha256"])
    print("Dataset:", DATA_OUT)
    print("Manifest:", MANIFEST_OUT)
    print("Protocol:", PROTOCOL_OUT)
    print("Previous research preserved.")


if __name__ == "__main__":
    main()
