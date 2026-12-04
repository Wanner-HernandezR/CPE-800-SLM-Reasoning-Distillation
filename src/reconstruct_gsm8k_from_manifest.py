import argparse
import hashlib
import json
from pathlib import Path

from datasets import load_dataset
from prepare_cot_data import prepare_example


def main():
    parser = argparse.ArgumentParser(
        description="Reconstruct GSM8K datasets from manifest V2."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional new directory for reconstructed files."
    )
    args = parser.parse_args()

    manifest_path = Path(
        "configs/gsm8k_dataset_manifest_v2.json"
    )

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    revision = manifest["dataset_revision"]

    upstream = load_dataset(
        "openai/gsm8k",
        "main",
        split="train",
        revision=revision
    )

    assert len(upstream) == 7473

    reconstructed = {}
    seen_indices = set()
    total = 0

    for label, info in manifest["datasets"].items():

        indices = [
            int(index)
            for index in info["source_indices"]
        ]

        assert len(indices) == info["count"]

        rows = []

        for index in indices:

            if index in seen_indices:
                raise ValueError(
                    f"Duplicate source index: {index}"
                )

            seen_indices.add(index)

            example = upstream[index]

            if label in ("training", "validation"):

                record = prepare_example(
                    index, example
                )

            else:

                reasoning, answer = (
                    example["answer"].rsplit("####", 1)
                )

                reasoning = reasoning.strip()
                answer = answer.strip().replace(",", "")

                record = {
                    "source": "openai/gsm8k/main/train",
                    "dataset_index": index,
                    "question": example["question"],
                    "reasoning": reasoning,
                    "final_answer": answer,
                    "response": (
                        reasoning
                        + "\nFINAL_ANSWER: "
                        + answer
                    )
                }

            rows.append(record)

        training_style = label in (
            "training",
            "validation"
        )

        line_ending = (
            "\r\n" if training_style else "\n"
        )

        content = "".join(
            json.dumps(
                row,
                ensure_ascii=training_style
            ) + line_ending
            for row in rows
        ).encode("utf-8")

        actual_sha = hashlib.sha256(
            content
        ).hexdigest()

        expected_sha = info["sha256"]

        if actual_sha != expected_sha:
            raise RuntimeError(
                f"SHA256 mismatch for {label}: "
                f"{actual_sha} != {expected_sha}"
            )

        filename = Path(info["path"]).name

        reconstructed[filename] = content
        total += len(rows)

        print(
            f"{label}: {len(rows)} records "
            f"| SHA256 MATCH"
        )

    assert total == manifest["total_records"]
    assert len(seen_indices) == total

    print("\n===== RECONSTRUCTION VERIFIED =====")
    print("Total records:", total)
    print("All checksums matched: YES")

    if args.output_dir is not None:

        destination = args.output_dir.resolve()
        protected = Path("data/processed").resolve()

        if (
            destination == protected
            or protected in destination.parents
        ):
            raise ValueError(
                "Cannot write inside data/processed."
            )

        if destination.exists():
            raise FileExistsError(
                f"Output directory already exists: {destination}"
            )

        destination.mkdir(
            parents=True,
            exist_ok=False
        )

        for filename, content in reconstructed.items():

            target = destination / filename

            with target.open("xb") as f:
                f.write(content)

        print("Saved reconstructed copies:", destination)

    else:
        print("Verification only: no datasets written.")


if __name__ == "__main__":
    main()
