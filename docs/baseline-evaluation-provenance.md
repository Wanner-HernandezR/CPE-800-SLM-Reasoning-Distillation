# Original Qwen GSM8K Baseline Provenance

## Evaluations

Two saved runs of the original Qwen2.5-0.5B-Instruct
model were compared on the same 1,319 official GSM8K
test questions.

| Measurement | Committed baseline | Later rerun |
|---|---:|---:|
| Correct predictions | 493 | 489 |
| Accuracy | 37.38% | 37.07% |

The committed baseline is stored in:

`results/qwen2.5_0.5b_gsm8k_base.json`

The separately preserved rerun is stored in:

`results/qwen2.5_0.5b_gsm8k_base_rerun_v1.json`

## Paired Comparison

The two evaluations contain the same 1,319 question
IDs, question texts, reference answers, and ordering.

- Both runs correct: 412
- Committed only correct: 81
- Rerun only correct: 77
- Both runs incorrect: 749
- Different generated responses: 980
- Different extracted predictions: 507
- Different correctness outcomes: 158

## Reproducibility Findings

The inspected baseline evaluator uses
`do_sample=False`.

The generated outputs nevertheless differ.
The precise reason has not been established.

Potential causes require further investigation;
no particular runtime, configuration, or numerical
source of variation is claimed as proven.

## Provenance and Interpretation

Both evaluations are preserved as distinct records.

The committed baseline was originally recorded as
493/1319. The later rerun recorded 489/1319.

The final research paper must explicitly identify
which run was used for each model comparison and
must not silently combine their predictions.

The 489/1319 result should not be represented as
identical to the earlier 493/1319 run.

Neither experiment is discarded.

## Historical Backup

A separate filesystem backup exists at:

`/home/wanner/CPE800_backups/pre_freeze_WXFP6p`

The backup also includes the original committed
baseline, later rerun, baseline checkpoint, and
185 V7 retry checkpoints.

This backup is local to the research server,
not a tracked GitHub artifact.
