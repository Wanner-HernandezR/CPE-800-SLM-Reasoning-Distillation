"""Build a project-held-out GSM8K V7 evaluation dataset."""

import csv
import hashlib
import json
import random
import re
from pathlib import Path

from datasets import load_dataset

SEED = 20261204
COUNT = 1000

MANIFEST = Path(
    "configs/gsm8k_dataset_manifest_v2.json"
)

DATA_OUTPUT = Path(
    "data/processed/gsm8k_v7_heldout1000_v1.jsonl"
)

MANIFEST_OUTPUT = Path(
    "configs/gsm8k_v7_heldout1000_manifest_v1.json"
)


def normalize(question):
    return re.sub(
        r"\s+", " ", question
    ).strip().casefold()


def collect_questions(obj, found):
    if isinstance(obj, dict):
        question = obj.get("question")

        if isinstance(question, str):
            found.add(normalize(question))

        for value in obj.values():
            collect_questions(value, found)

    elif isinstance(obj, list):
        for value in obj:
            collect_questions(value, found)


def main():
    if DATA_OUTPUT.exists() or MANIFEST_OUTPUT.exists():
        raise FileExistsError(
            "V7 dataset or manifest already exists. "
            "Refusing to overwrite existing research."
        )

    manifest = json.loads(
        MANIFEST.read_text(encoding="utf-8")
    )

    used_indices = set()

    for info in manifest["datasets"].values():
        used_indices.update(
            int(i) for i in info["source_indices"]
        )

        actual_sha = hashlib.sha256(
            Path(info["path"]).read_bytes()
        ).hexdigest()

        assert actual_sha == info["sha256"]

    assert len(used_indices) == 2124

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

    for path in sorted(Path("results").glob("*.json")):
        with path.open(encoding="utf-8") as f:
            collect_questions(
                json.load(f),
                historical_questions
            )

    for path in sorted(Path("results").glob("*.csv")):
        with path.open(
            encoding="utf-8",
            newline=""
        ) as f:
            for row in csv.DictReader(f):
                if row.get("question"):
                    historical_questions.add(
                        normalize(row["question"])
                    )

    revision = manifest["dataset_revision"]

    dataset = load_dataset(
        "openai/gsm8k",
        "main",
        split="train",
        revision=revision
    )

    assert len(dataset) == 7473

    eligible = []
    eligible_questions = set()

    for index, example in enumerate(dataset):
        normalized = normalize(example["question"])

        if index in used_indices:
            continue

        if normalized in historical_questions:
            continue

        if normalized in eligible_questions:
            continue

        eligible.append(index)
        eligible_questions.add(normalized)

    print("Eligible unused questions:", len(eligible))

    assert len(eligible) == 5349, (
        "Eligible pool changed. Review before proceeding."
    )

    selected = random.Random(SEED).sample(
        sorted(eligible),
        COUNT
    )

    assert len(set(selected)) == COUNT
    assert not (set(selected) & used_indices)

    rows = []

    for index in selected:
        example = dataset[index]

        reasoning, answer = (
            example["answer"].rsplit("####", 1)
        )

        reasoning = reasoning.strip()
        answer = answer.strip().replace(",", "")

        rows.append({
            "source": "openai/gsm8k/main/train",
            "dataset_index": index,
            "question": example["question"],
            "reasoning": reasoning,
            "final_answer": answer,
            "response": (
                reasoning + "\nFINAL_ANSWER: " + answer
            )
        })

    content = "".join(
        json.dumps(row, ensure_ascii=False) + "\n"
        for row in rows
    ).encode("utf-8")

    digest = hashlib.sha256(content).hexdigest()

    output_manifest = {
        "experiment": "V7 project-held-out evaluation",
        "source_dataset": "openai/gsm8k",
        "configuration": "main",
        "source_split": "train",
        "upstream_revision": revision,
        "selection_seed": SEED,
        "selection_method": (
            "Python random.Random(seed).sample "
            "from sorted eligible source indices"
        ),
        "excluded_project_indices": len(used_indices),
        "historical_question_texts": len(
            historical_questions
        ),
        "eligible_pool_size": len(eligible),
        "sample_count": COUNT,
        "source_indices": selected,
        "dataset_file": str(DATA_OUTPUT),
        "sha256": digest,
        "notes": (
            "Project-held-out GSM8K training-partition "
            "subset. Not an official test set. "
            "No proof of pretraining non-exposure."
        )
    }

    DATA_OUTPUT.parent.mkdir(
        parents=True, exist_ok=True
    )

    MANIFEST_OUTPUT.parent.mkdir(
        parents=True, exist_ok=True
    )

    with DATA_OUTPUT.open("xb") as f:
        f.write(content)

    with MANIFEST_OUTPUT.open(
        "x", encoding="utf-8"
    ) as f:
        json.dump(output_manifest, f, indent=2)

    print("\n===== STEP 61 COMPLETE =====")
    print("Selected questions:", len(rows))
    print("Selection seed:", SEED)
    print("Question overlap with historical pool: 0")
    print("Dataset SHA256:", digest)
    print("Dataset:", DATA_OUTPUT)
    print("Manifest:", MANIFEST_OUTPUT)
    print("Previous datasets and results preserved.")


if __name__ == "__main__":
    main()
