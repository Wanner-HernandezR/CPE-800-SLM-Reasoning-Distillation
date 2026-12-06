# Original Qwen GSM8K Baseline Provenance

## 1. Baseline Evaluations

During my CPE 800 experiments, I compared two saved evaluations of the original Qwen2.5-0.5B-Instruct model using the same 1,319 questions from the official GSM8K test set.

Although both evaluations used the same questions and reference answers, they produced slightly different accuracy results.

| Measurement | Original Committed Baseline | Later Rerun |
|---|---:|---:|
| Correct answers | 493 | 489 |
| Accuracy | 37.38% | 37.07% |

The original committed evaluation is stored in:

`results/qwen2.5_0.5b_gsm8k_base.json`

The later rerun is stored separately in:

`results/qwen2.5_0.5b_gsm8k_base_rerun_v1.json`

I preserved both files so that the original results would remain available for comparison.

## 2. Comparison of Individual Predictions

To understand the difference between the evaluations, I compared the saved predictions question by question.

Both files contain the same 1,319 question IDs, question texts, reference answers, and ordering.

The comparison produced the following results:

| Comparison | Number of Questions |
|---|---:|
| Correct in both runs | 412 |
| Correct only in the committed baseline | 81 |
| Correct only in the later rerun | 77 |
| Incorrect in both runs | 749 |
| Different generated responses | 980 |
| Different extracted predictions | 507 |
| Different correctness outcomes | 158 |

These results show that the difference was not limited to four questions. Although the total accuracy changed only slightly, the model generated different responses for 980 of the 1,319 questions.

The two evaluations also disagreed on correctness for 158 questions. The committed baseline answered 81 questions correctly that the rerun missed, while the rerun answered 77 questions correctly that the committed baseline missed.

This explains the difference of four correct answers between the two evaluations.

## 3. Reproducibility Findings

I reviewed the baseline evaluation script and confirmed that it uses `do_sample=False`.

However, the two saved evaluations still contain different generated responses.

I have not established the exact cause of these differences. Additional investigation would be needed to determine whether they are related to the execution environment, model configuration, numerical behavior, or other factors.

Because the cause has not been verified, I do not attribute the differences to any particular source.

## 4. Interpreting the Baseline Results

Both evaluations are preserved as separate experimental records.

The original committed baseline reported **493 correct answers out of 1,319 (37.38%)**, while the later rerun reported **489 correct answers out of 1,319 (37.07%)**.

The difference is relatively small in overall accuracy, but the question-level comparison shows that the generated predictions were not identical.

For this reason, I keep the results separate and identify which baseline was used in each experimental comparison.

The 489-correct rerun should not be treated as an identical reproduction of the earlier 493-correct evaluation simply because both used the same test questions.

The separate KAR V2 evaluation also recorded an original-student baseline of 494 correct answers out of 1,319 (37.45%). That result belongs to the V2 evaluation series and should not be combined with these historical runs without verifying that their evaluation settings and predictions are comparable.

The historical correction from 487 to 489 correct answers through answer-extraction changes is also separate from the difference between the saved baseline runs.

I have retained these distinctions in the research documentation to avoid presenting results from different evaluations as though they came from one matched experiment.

## 5. Historical Backup

Before the final code and documentation review, a separate backup of the research files was saved on the Stevens Linux machine at:

`/home/wanner/CPE800_backups/pre_freeze_WXFP6p`

The backup contains copies of the original committed baseline, the later rerun, the baseline checkpoint, and 185 V7 retry checkpoints.

This backup is stored locally on the research server and is not included in the GitHub repository.

The saved GitHub results and the local backup serve different purposes. The repository contains the documented experimental artifacts, while the backup preserves additional historical files from earlier stages of the project.
