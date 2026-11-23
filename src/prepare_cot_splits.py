
import json
import random
from pathlib import Path

from datasets import load_dataset
from prepare_cot_data import prepare_example


SEED = 42
TRAIN_SIZE = 256
VAL_SIZE = 100

PILOT_PATH = Path(
    "data/processed/gsm8k_reference_cot_pilot.jsonl"
)

TRAIN_PATH = Path(
    "data/processed/gsm8k_reference_cot_train.jsonl"
)

VAL_PATH = Path(
    "data/processed/gsm8k_reference_cot_validation.jsonl"
)


def read_pilot_ids(path):
    with path.open(encoding="utf-8") as file:
        return {
            int(json.loads(line)["dataset_index"])
            for line in file if line.strip()
        }


def save_examples(path, dataset, indices):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        for index in indices:
            example = prepare_example(index, dataset[index])
            file.write(json.dumps(example) + "\n")


def main():
    print("Loading GSM8K training data...")
    dataset = load_dataset(
        "openai/gsm8k", "main", split="train"
    )

    pilot_ids = read_pilot_ids(PILOT_PATH)

    if len(pilot_ids) > TRAIN_SIZE:
        raise ValueError("Pilot exceeds training size.")

    if any(i < 0 or i >= len(dataset) for i in pilot_ids):
        raise ValueError("Invalid pilot dataset index.")

    available = [
        i for i in range(len(dataset))
        if i not in pilot_ids
    ]

    rng = random.Random(SEED)
    rng.shuffle(available)

    validation_ids = available[:VAL_SIZE]

    extra_count = TRAIN_SIZE - len(pilot_ids)
    extra_train_ids = available[
        VAL_SIZE:VAL_SIZE + extra_count
    ]

    train_ids = sorted(pilot_ids) + extra_train_ids
    rng.shuffle(train_ids)

    assert len(train_ids) == TRAIN_SIZE
    assert len(validation_ids) == VAL_SIZE
    assert not (set(train_ids) & set(validation_ids))

    save_examples(TRAIN_PATH, dataset, train_ids)
    save_examples(VAL_PATH, dataset, validation_ids)

    print(f"Training examples: {len(train_ids)}")
    print(f"Validation examples: {len(validation_ids)}")
    print("Overlap: 0")
    print(f"Training saved: {TRAIN_PATH}")
    print(f"Validation saved: {VAL_PATH}")


if __name__ == "__main__":
    main()
