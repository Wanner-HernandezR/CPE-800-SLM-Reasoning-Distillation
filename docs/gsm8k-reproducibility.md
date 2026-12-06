# GSM8K Dataset Reproducibility

## 1. Overview

This document explains how I prepared and reconstructed the GSM8K datasets used in my CPE 800 research project, *Student-Aware Step-Level Reasoning Distillation for Small Language Models*.

For the experiments, I selected four subsets from the official GSM8K training partition. These subsets were used for model training, validation, development, and confirmation testing.

| Dataset | Number of Questions |
|---|---:|
| Training | 1,024 |
| Validation | 100 |
| Development | 500 |
| Confirmation | 500 |
| **Total** | **2,124** |

I checked the selected records to ensure that the four subsets did not share source indices or duplicate question text.

The purpose of keeping these datasets separate was to avoid evaluating changes on the same examples used for fine-tuning within this project.

## 2. Original GSM8K Dataset

The datasets were prepared using the following source:

**Dataset:** `openai/gsm8k`  
**Configuration:** `main`  
**Source split:** `train`

**Verified compatible revision:**

`740312add88f781978c0658806c59bc2815b9866`

I checked this revision against the 2,124 saved questions and their numerical reference answers. The records matched the data used in the project.

However, I cannot independently confirm that this was the exact upstream revision originally downloaded when the experiments began. It is the revision I verified as compatible with the saved data.

## 3. Dataset Manifest

To make the dataset preparation reproducible, I created a manifest that records the information needed to reconstruct the four subsets.

The manifest is located at:

`configs/gsm8k_dataset_manifest_v2.json`

It includes:

- The original GSM8K source indices for each subset.
- The number of records in each subset.
- SHA256 checksums for the prepared datasets.
- The dataset source and compatible revision.
- The formatting and preparation differences used when generating the local files.

The generated dataset files are not tracked in Git because they can be reconstructed using the manifest and preparation script.

## 4. Reconstructing the Datasets

The reconstruction script is located at:

`src/reconstruct_gsm8k_from_manifest.py`

After installing the project's Python dependencies, the datasets can be checked from the repository's root directory.

To reconstruct and verify the data without saving new files:

```bash
python src/reconstruct_gsm8k_from_manifest.py
```

The script retrieves the selected GSM8K revision, reconstructs the four datasets, and compares their SHA256 checksums against the values in Manifest V2.

By default, the reconstruction runs without writing dataset files.

To save reconstructed copies in a separate verification directory:

```bash
python src/reconstruct_gsm8k_from_manifest.py \
  --output-dir ../gsm8k_reconstructed_verification
```

The output directory should be new and should not contain existing experimental data.

The current reproducibility documentation describes a safeguard that prevents writing reconstructed files directly into `data/processed`. This is intended to protect the original prepared datasets from accidental replacement.

## 5. Dataset Preparation and Formatting

During reconstruction, I also had to account for differences in how the original subsets were prepared.

Although all four subsets came from GSM8K, the training and validation files were formatted differently from the development and confirmation files.

### Training and Validation Datasets

The preparation process:

- Removed GSM8K calculator annotations.
- Used the `Final answer:` response format.
- Serialized JSON with ASCII escaping.
- Used CRLF line endings.

### Development and Confirmation Datasets

The preparation process:

- Preserved the original calculator annotations.
- Used the `FINAL_ANSWER:` response format.
- Serialized JSON without ASCII escaping.
- Used LF line endings.

These details matter because even small formatting differences can change a file's SHA256 checksum.

During verification, I also found ten training answers that differed from the upstream dataset only in thousands-separator formatting. The numerical answers were equivalent.

After accounting for the recorded formatting rules, all four reconstructed datasets matched their expected SHA256 checksums.

## 6. Verification Results

The dataset reconstruction was tested using a separate temporary directory.

| Dataset | Records | SHA256 Verification |
|---|---:|---|
| Training | 1,024 | Match |
| Validation | 100 | Match |
| Development | 500 | Match |
| Confirmation | 500 | Match |
| **Total** | **2,124** | **All matched** |

These results confirm that the reconstruction process can recreate the saved dataset files from the recorded source revision and preparation rules.

This is important for my experiments because it allows the same prepared examples to be recovered without relying on the original files stored on my research machine.

## 7. Limitations

There are several limitations to consider when reproducing the datasets and interpreting the experimental results.

First, the development and confirmation datasets were selected from the official GSM8K training partition, not from the official test partition.

Although these questions were held out from my project's fine-tuning subset, I cannot establish whether the pretrained Qwen model encountered them during its original training.

Second, matching SHA256 checksums confirms that the reconstructed dataset files match the recorded versions. It does not independently reproduce the model's training process or evaluation results.

Reproducing the full experiments also requires the corresponding:

- Student model and checkpoint.
- Training and evaluation scripts.
- Python environment and library versions.
- Model configurations and random seeds.
- Recorded evaluation settings.

The dataset reconstruction addresses one part of reproducibility: making sure the same prepared questions and reference answers can be recovered for future experiments.
