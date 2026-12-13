# Professor Verification and Reproducibility — CPE 800

**Project:** Student-Aware Step-Level Reasoning Distillation for Small Language Models

**Student model:** Qwen/Qwen2.5-0.5B-Instruct  
**Benchmark:** GSM8K  
**Last verified:** December 6, 2026

This document explains how to reproduce the main parts of my CPE 800 project, including dataset preparation, the KEEP/ADAPT/REMOVE (KAR) V2 implementation, and evaluation of the trained student model.

I used the reference reasoning provided in GSM8K rather than generating new reasoning chains with a separate teacher model.

The KAR V2 implementation uses explicit approvals and validation checks before modifying reasoning steps. Although I implemented and tested this workflow, reasoning dependencies are still evaluated using heuristic checks, and mathematical equivalence is not automatically guaranteed.

## 1. Setting Up the Environment

The project code, selected experimental results, and saved KAR V2 LoRA adapter are available in the repository's `main` branch.

Clone the repository:

```bash
git clone https://github.com/Wanner-HernandezR/CPE-800-SLM-Reasoning-Distillation.git
cd CPE-800-SLM-Reasoning-Distillation
```

Record the Git revision:

```bash
git rev-parse HEAD
```

Create a Python environment and install the required packages:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The experiments used Python 3.11 and pinned package versions, including PyTorch 2.7.1, Transformers 4.52.4, PEFT 0.15.2, and Datasets 3.6.0. The remaining dependencies are listed in `requirements.txt`.

A compatible GPU is recommended for model evaluation. The Qwen base model must also be available through Hugging Face or a local model cache.

When reproducing results, the Git commit, Python version, GPU, and installed package versions should be recorded.

## 2. Reconstructing the GSM8K Datasets

I included a reconstruction script so that the prepared datasets do not have to be transferred from my local machine.

On a fresh repository checkout, run:

```bash
python src/reconstruct_gsm8k_from_manifest.py
```

The script uses the saved manifest:

`configs/gsm8k_dataset_manifest_v2.json`

On December 6, 2026, I tested the reconstruction using a separate temporary directory on my Linux machine. All four datasets were reconstructed, and their SHA256 checksums matched the expected values.

| Dataset | Records | SHA256 Check |
|---|---:|---|
| Training | 1,024 | Match |
| Validation | 100 | Match |
| Development | 500 | Match |
| Confirmation | 500 | Match |
| **Total** | **2,124** | **All matched** |

These results confirm that the reconstruction produced files matching the recorded manifest. Existing datasets should be checked before running the reconstruction in a directory that already contains files.


### Preparing the Dataset for the KAR V2 Integration Test

The reconstruction command above verifies dataset integrity but does not write files. On a fresh repository checkout, the KAR V2 integration test also requires the reconstructed training dataset.

To save the verified datasets into a new directory:

```bash
python src/reconstruct_gsm8k_from_manifest.py --output-dir ../cpe800_reconstructed_gsm8k
```

Then prepare the local training dataset:

```bash
mkdir -p data/processed
cp -n ../cpe800_reconstructed_gsm8k/gsm8k_reference_cot_train1024.jsonl data/processed/
```

The output directory must not already exist. The copy command avoids overwriting an existing file. The local `data/processed/` directory is excluded from Git tracking.


## 3. Testing the KAR V2 Implementation

The integration test checks whether the approved KEEP, ADAPT, and REMOVE actions are applied correctly when constructing the transformed training dataset.

Run:

```bash
bash tests/step144_v2_integration.sh
```

I ran the test successfully on December 6, 2026.

### Recorded Integration Results

| Item | Count |
|---|---:|
| Training examples | 1,024 |
| Reasoning steps | 3,718 |
| KEEP decisions | 3,712 |
| ADAPT decisions | 5 |
| REMOVE decisions | 1 |
| Modified examples | 6 |
| Unchanged examples | 1,018 |

The test also confirmed that the original final answers and unrelated reasoning steps remained unchanged.

To check the approval safeguards, I tested a deliberately corrupted ADAPT approval. The implementation rejected it and did not create an invalid training dataset.

The test completed with exit code 0, removed its temporary files, and did not start model training.

The main files associated with the implementation are:

- `src/build_kar_training_data_v2.py`
- `results/kar_training_v2_step146.jsonl`
- `results/kar_training_v2_step146_audit.json`
- `configs/kar_adaptation_approvals_v2.json`
- `configs/kar_removal_approvals_v1.json`

These tests confirm that the implemented transformations and validation checks behaved as expected. They do not prove that every possible reasoning modification would be mathematically correct.

## 4. Loading and Testing the Saved LoRA Model

The trained KAR V2 LoRA adapter is saved at:

`checkpoints/gsm8k_kar_v2_1024_lr5e5_stevens/`

I used a five-question test to check whether the saved model could be loaded and evaluated without retraining.

Run:

```bash
python src/evaluate_full_cot.py --model Qwen/Qwen2.5-0.5B-Instruct --adapter checkpoints/gsm8k_kar_v2_1024_lr5e5_stevens --max-samples 5 --max-new-tokens 512 --output /tmp/kar_v2_professor_smoke.json
```

I ran this command successfully on December 6, 2026. The base Qwen model and LoRA adapter loaded, and the evaluator completed all five questions.

| Model | Correct | Accuracy |
|---|---:|---:|
| Original Qwen student | 2/5 | 40% |
| KAR V2 LoRA student | 1/5 | 20% |

The evaluation completed with exit code 0 and saved its output to:

`/tmp/kar_v2_professor_smoke.json`

The purpose of this test is to verify that model loading and inference work. Five questions are not enough to estimate the model's overall accuracy.

Transformers displayed warnings about some generation parameters being ignored, but these warnings did not prevent the evaluation from completing.

## 5. Reproducing the Full GSM8K Evaluation

The saved KAR V2 model can also be evaluated on the full GSM8K test set of 1,319 questions.

To view the evaluator's available options:

```bash
python src/evaluate_full_cot.py --help
```

To run the full evaluation:

```bash
python src/evaluate_full_cot.py --model Qwen/Qwen2.5-0.5B-Instruct --adapter checkpoints/gsm8k_kar_v2_1024_lr5e5_stevens --max-samples 1319 --max-new-tokens 512 --output /tmp/kar_v2_professor_full.json
```

The recorded experiment used greedy decoding with a maximum of 512 generated tokens.

The archived full-test results are available in:

`results/kar_v2_gsm8k_step148.json`

### Recorded KAR V2 Results

| Model | Correct Answers | Accuracy |
|---|---:|---:|
| Original Qwen student | 494/1,319 | 37.45% |
| KAR V2 LoRA student | 384/1,319 | 29.11% |

The KAR V2 model scored **8.34 percentage points below its paired original-student baseline**.

These are the results from the archived STEP 148 evaluation. I verified the five-question inference test again on December 6, 2026, but I have not independently rerun the complete 1,319-question evaluation in the merged review worktree.

The evaluator also supports a `--baseline` option. Any new comparison against the archived baseline should confirm that the same baseline predictions and evaluation settings are being used.

### Earlier Training Experiments

Before KAR V2, I evaluated Full Chain-of-Thought (CoT) fine-tuning and student-aware loss weighting.

The historical corrected evaluation recorded:

| Model | Correct Answers | Accuracy |
|---|---:|---:|
| Original Qwen student | 489/1,319 | 37.07% |
| Full-CoT LoRA | 405/1,319 | 30.71% |
| Student-aware weighted LoRA | 396/1,319 | 30.02% |

A separate committed original-student baseline records 493 correct answers out of 1,319. The differences between saved baseline predictions have not been fully reconciled.

I have kept these earlier results separate from the KAR V2 comparison because the evaluation histories have not all been verified as matching runs. They should not be interpreted as one controlled experiment.

## 6. Research Limitations

The KAR V2 experiment shows that I was able to construct a transformed reasoning dataset using approved KEEP, ADAPT, and REMOVE actions, train a LoRA model on that dataset, and evaluate the resulting model.

However, the experiment did not improve accuracy on the held-out GSM8K test set.

One important limitation is that only six of the 1,024 training examples were modified. Most of the dataset remained unchanged, making it difficult to determine how much of the model's performance was affected by those modifications rather than fine-tuning itself.

The framework also uses student negative log-likelihood (NLL) to estimate how difficult a reasoning step is to predict. NLL does not directly measure mathematical correctness or whether modifying the step will improve final-answer accuracy.

Additional limitations include the use of manual approvals, heuristic reasoning-dependency checks, limited adaptation coverage, and evaluation with a single student architecture without repeated training across multiple random seeds.

The results therefore demonstrate that the conservative workflow can be implemented and evaluated. They do not establish improved accuracy, training efficiency, or superiority over existing distillation methods.

## 7. How to Verify the Project

For a basic review of the implementation and saved model, I recommend the following steps:

1. Clone the repository and install the required dependencies.
2. Reconstruct the prepared GSM8K datasets and confirm the SHA256 checksums.
3. Run the KAR V2 integration test.
4. Load the saved LoRA adapter and complete the five-question inference test.
5. Review the archived 1,319-question GSM8K evaluation results.
6. Optionally rerun the full test evaluation.

The trained LoRA adapter is already included in the repository, so retraining is not necessary to review the saved model or reproduce its inference behavior.
