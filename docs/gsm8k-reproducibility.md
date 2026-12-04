# GSM8K Dataset Reproducibility

## Overview

This document describes how to reproduce the four local
GSM8K subsets used in the CPE 800 research project,
Student-Aware Step-Level Reasoning Distillation for
Small Language Models.

All four subsets were selected from the official GSM8K
training partition.

| Subset | Records |
|---|---:|
| Training | 1,024 |
| Validation | 100 |
| Development | 500 |
| Confirmation | 500 |
| Total | 2,124 |

The four subsets contain no overlapping source indices
or duplicate question text.

## Upstream Dataset

Repository: openai/gsm8k

Configuration: main

Source split: train

Verified compatible revision:
740312add88f781978c0658806c59bc2815b9866

This revision was verified against all 2,124 saved
questions and numerical reference answers.

The exact revision originally downloaded during
the experiments is not independently known.

## Dataset Manifest

The reproducibility manifest is located at:

configs/gsm8k_dataset_manifest_v2.json

The manifest records:

- Source indices for every subset.
- Record counts.
- SHA256 checksums.
- Dataset source labels.
- Upstream revision compatibility.
- Validation and formatting differences.

The original dataset files are intentionally excluded
from Git tracking.

## Reconstruction

Install the project dependencies in the intended
Python environment.

Run the following command from the repository root:

    python src/reconstruct_gsm8k_from_manifest.py

The script downloads the pinned GSM8K revision,
reconstructs each subset in memory, and verifies
the SHA256 checksums against Manifest V2.

By default, no dataset files are written.

To save reconstructed copies, provide a new output
directory that does not already exist:

    python src/reconstruct_gsm8k_from_manifest.py \
      --output-dir ../gsm8k_reconstructed_verification

The script refuses to write inside data/processed.

## Dataset Preparation Differences

Training and validation subsets:

- Remove GSM8K calculator annotations.
- Use the `Final answer:` response format.
- Serialize JSON with ASCII escaping.
- Use CRLF line endings.

Development and confirmation subsets:

- Preserve original calculator annotations.
- Use the `FINAL_ANSWER:` response format.
- Serialize JSON without ASCII escaping.
- Use LF line endings.

All four reconstructed datasets matched the recorded
SHA256 checksums during verification.

Ten training answers differed from upstream only
in thousands-separator formatting. Their numerical
values were equivalent.

## Evaluation Limitations

The development and confirmation subsets come from
the official GSM8K training partition, not its
official test partition.

They were held out from this project's model
fine-tuning subset, but this does not establish
that the underlying pretrained language model
never encountered these questions.

The checksum verification establishes exact dataset
reconstruction. It does not independently reproduce
model training, inference, or experimental results.

Reproducing those experiments also requires the
corresponding model configuration, dependencies,
random seeds, evaluation code, and checkpoints.
