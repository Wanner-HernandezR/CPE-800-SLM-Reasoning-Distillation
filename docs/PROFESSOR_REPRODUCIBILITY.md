# Professor Verification and Reproducibility — CPE 800

**Project:** Student-Aware Step-Level Reasoning Distillation for Small Language Models

**Student model:** Qwen/Qwen2.5-0.5B-Instruct

**Benchmark:** GSM8K

**Verification date:** December 6, 2026

This guide describes the verified KAR V2 implementation, saved LoRA adapter, dataset reconstruction, and GSM8K evaluation. The project used GSM8K reference reasoning rather than newly generated teacher traces.

The conservative KEEP/ADAPT/REMOVE workflow uses explicit approvals and structural safeguards. Fully automatic proof of reasoning dependencies or semantic equivalence has not been established.

## 1. Fresh environment

After the reviewed changes are merged into GitHub main:

```bash
git clone https://github.com/Wanner-HernandezR/CPE-800-SLM-Reasoning-Distillation.git
cd CPE-800-SLM-Reasoning-Distillation

git rev-parse HEAD

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The pinned dependencies include PyTorch 2.7.1, Transformers 4.52.4, PEFT 0.15.2, Datasets 3.6.0, Accelerate 1.7.0, tqdm 4.67.1, and PyYAML 6.0.2.

A compatible GPU is recommended. The base Qwen model must be available from Hugging Face or a local cache.

Record the commit SHA, Python version, GPU configuration, and library versions when reproducing results.

## 2. Reconstruct GSM8K datasets

On a fresh checkout, run:

```bash
python src/reconstruct_gsm8k_from_manifest.py --output-dir data/processed
```

The reconstruction uses `configs/gsm8k_dataset_manifest_v2.json`.

Verified on December 6, 2026:

| Split | Records | SHA256 |
|---|---:|---|
| Training | 1,024 | MATCH |
| Validation | 100 | MATCH |
| Development | 500 | MATCH |
| Confirmation | 500 | MATCH |
| Total | 2,124 | All matched |

The reconstruction was independently tested in a temporary directory. Do not overwrite existing datasets without checking them first.

## 3. Verify KEEP/ADAPT/REMOVE integration

Run:

```bash
bash tests/step144_v2_integration.sh
```

Verified results:

- Training examples: 1,024
- Reasoning steps: 3,718
- KEEP: 3,712
- ADAPT: 5
- REMOVE: 1
- Changed examples: 6
- Unchanged examples: 1,018
- Original final answers preserved: YES
- Unrelated reasoning preserved: YES
- Corrupted ADAPT approval rejected: YES
- Exit code: 0

The test completed without modifying the permanent training dataset or starting model training.

Relevant artifacts:

- `src/build_kar_training_data_v2.py`
- `results/kar_training_v2_step146.jsonl`
- `results/kar_training_v2_step146_audit.json`
- `configs/kar_adaptation_approvals_v2.json`
- `configs/kar_removal_approvals_v1.json`

These tests validate the implemented safeguards, not arbitrary mathematical correctness or automated semantic equivalence.

## 4. Verify the saved LoRA model

The saved adapter is located at:

`checkpoints/gsm8k_kar_v2_1024_lr5e5_stevens/`

Run the five-question smoke test:

```bash
python src/evaluate_full_cot.py --model Qwen/Qwen2.5-0.5B-Instruct --adapter checkpoints/gsm8k_kar_v2_1024_lr5e5_stevens --max-samples 5 --max-new-tokens 512 --output /tmp/kar_v2_professor_smoke.json
```

Verified on December 6, 2026:

- Base Qwen model loaded successfully.
- Saved V2 LoRA adapter loaded successfully.
- All five questions were evaluated.
- Original student: 2/5 (40%).
- V2 LoRA student: 1/5 (20%).
- Exit code: 0.

The five-question evaluation is only a functional smoke test. It is not a representative estimate of full-test accuracy.

Nonfatal generation-parameter warnings appeared but did not prevent inference.

## 5. Reproduce the full GSM8K evaluation

The evaluator supports the following options:

```bash
python src/evaluate_full_cot.py --help
```

To evaluate all 1,319 test questions:

```bash
python src/evaluate_full_cot.py --model Qwen/Qwen2.5-0.5B-Instruct --adapter checkpoints/gsm8k_kar_v2_1024_lr5e5_stevens --max-samples 1319 --max-new-tokens 512 --output /tmp/kar_v2_professor_full.json
```

The five-question invocation was verified. The complete 1,319-question invocation has not been independently rerun in the merged review worktree.

Use the recorded evaluation settings and greedy decoding, and preserve the archived evaluation file:

`results/kar_v2_gsm8k_step148.json`

Recorded V2-series results:

| Model | Correct | Accuracy |
|---|---:|---:|
| Original Qwen student | 494/1,319 | 37.45% |
| KAR V2 LoRA student | 384/1,319 | 29.11% |

The V2 model performed 8.34 percentage points below its paired baseline.

Historical separate evaluation series:

- Corrected historical original: 489/1,319 (37.07%)
- Full-CoT LoRA: 405/1,319 (30.71%)
- Student-aware weighted LoRA: 396/1,319 (30.02%)

Another committed baseline records 493/1,319. The differing generated-response provenance remains unresolved.

Do not combine results from these separate evaluation series as if they were one matched experiment.

## 6. Research limitations

The conservative KAR V2 implementation produced transformed training data, was used for LoRA fine-tuning, and has an archived full-test evaluation.

However, the V2 experiment did not improve held-out GSM8K accuracy.

Only six of the 1,024 training examples were modified. The experiment did not isolate the causal effect of those six modifications from the effects of fine-tuning.

Student negative log-likelihood measures predictability, not mathematical correctness.

Fully automatic reasoning-dependency validation, larger-scale adaptation coverage, efficiency improvements, and superiority over existing distillation methods have not been established.

## 7. Recommended advisor verification

For a minimal independent verification:

1. Clone the reviewed repository revision.
2. Install the pinned dependencies.
3. Reconstruct and verify the GSM8K datasets.
4. Run the KAR V2 integration test.
5. Load the saved LoRA adapter and run the five-question smoke test.
6. Optionally rerun all 1,319 GSM8K test questions.

No retraining is necessary for these checks when the saved adapter is available.
