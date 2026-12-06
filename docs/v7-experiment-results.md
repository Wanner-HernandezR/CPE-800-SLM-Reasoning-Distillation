# V7: Verifier-Prioritized Independent Re-Solving

## 1. Research Objective

For the V7 experiment, I investigated whether selecting answers with detected arithmetic errors for a second attempt would improve accuracy compared with randomly selecting answers for another attempt.

The experiment used the original Qwen2.5-0.5B-Instruct model without fine-tuning or a LoRA adapter.

I compared three approaches: keeping the original model answer, retrying questions prioritized by an arithmetic verifier, and retrying randomly selected questions.

The purpose was to determine whether identifying potentially incorrect answers could make inference-time retries more useful.

V7 is separate from my KEEP/ADAPT/REMOVE (KAR) reasoning-distillation framework. It examines how answers are selected for independent re-solving rather than changing the model's training data.

## 2. Dataset

I used 1,000 questions selected from the official GSM8K training partition. These questions were kept separate from the examples previously assigned to this project's training, validation, development, and confirmation subsets.

### Dataset Selection

| Item | Value |
|---|---|
| Dataset | `openai/gsm8k` |
| Configuration | `main` |
| Source partition | `train` |
| Evaluation questions | 1,000 |
| Selection seed | 20261204 |
| Previously allocated examples excluded | 2,124 |
| Eligible questions | 5,349 |
| Overlap with inspected historical questions | 0 |

The dataset is stored at:

`data/processed/gsm8k_v7_heldout1000_v1.jsonl`

The selection manifest is stored at:

`configs/gsm8k_v7_heldout1000_manifest_v1.json`

**Dataset SHA256:**

`0229026279079f0b56aac972dc2182f1f64eb7a69376e329a7c05896d95810e0`

Although these questions were held out from the project's earlier experimental subsets, they came from GSM8K's official training partition rather than its official test set.

I therefore cannot rule out the possibility that the original pretrained Qwen model encountered some of these questions during its pretraining.

## 3. Experimental Setup

Before running the V7 model evaluation, I committed the dataset design and experimental protocol so the selection rules and settings would be recorded.

The configuration files are:

- `configs/v7_protocol_v1.json`
- `configs/v7_retry_selection_v1.json`

### Evaluation Settings

| Setting | Value |
|---|---|
| Student model | Qwen/Qwen2.5-0.5B-Instruct |
| LoRA adapter | None |
| Decoding | Greedy |
| Maximum generated tokens | 512 |
| Retry-selection seed | 20261205 |
| Retry budget | 100 per method |
| Retry prompt | Same for both methods |
| Gold answers used for selection | No |

I compared the following methods.

**Original Qwen:** The model generated one answer for each question. These answers served as the baseline, with no retry performed.

**V7A — Verifier-Prioritized Retry:** An arithmetic checker was used to flag responses containing certain arithmetic inconsistencies. Flagged responses received priority for retrying. If fewer than 100 were flagged, the remaining retry slots were filled by randomly selecting unflagged responses.

**V7B — Random Retry:** A random selection of 100 questions received another attempt, without using the arithmetic checker to determine which questions to retry.

Both retry methods used the same prompt, which asked the model to solve the question independently.

The retry prompt did not include the original model answer, its earlier reasoning, the arithmetic-verifier flags, or feedback explaining what might have been incorrect.

This distinction matters because the model was asked to solve the problem again, not to repair a specific error in its previous solution.

## 4. Retry Selection

After evaluating the 1,000 baseline responses, the arithmetic verifier flagged 28 questions.

V7A selected all 28 flagged questions and randomly selected another 72 from the unflagged responses to reach the 100-question budget.

V7B independently selected 100 questions at random. Only one of those questions had been flagged by the arithmetic verifier.

| Selection Detail | V7A | V7B |
|---|---:|---:|
| Verifier-flagged questions selected | 28 | 1 |
| Unflagged questions selected | 72 | 99 |
| Total retries | 100 | 100 |

The two methods selected 15 of the same questions.

As a result, there were 185 unique retry generations rather than 200. For questions selected by both methods, the same generated retry response was reused.

This allowed both methods to be compared with an equal retry budget while avoiding duplicate generation for overlapping questions.

## 5. Original Evaluation Results

The original frozen scoring compared extracted model answers with the gold-answer strings.

The recorded results were:

| Method | Correct Answers | Accuracy |
|---|---:|---:|
| Original Qwen | 501/1,000 | 50.10% |
| V7A — Verifier-Prioritized | 475/1,000 | 47.50% |
| V7B — Random Retry | 456/1,000 | 45.60% |

Both retry methods performed worse than keeping the original model answers.

V7A performed better than V7B, but neither approach improved overall accuracy.

The original frozen results were preserved without modification. A separate numerical-equivalence analysis was conducted afterward to check whether strict answer formatting affected the scores.

## 6. Numerical-Equivalence Analysis

During a later review of the scoring results, I found that some answers were mathematically equivalent but had been marked incorrect because their text formats differed.

For example, `80.00` and `80` represent the same numerical value, even though their strings are different.

To account for this, I conducted a secondary analysis using finite Decimal values after removing thousands separators.

### Updated Numerical Scoring

| Method | Correct Answers | Accuracy |
|---|---:|---:|
| Original Qwen | 520/1,000 | 52.00% |
| V7A — Verifier-Prioritized | 493/1,000 | 49.30% |
| V7B — Random Retry | 474/1,000 | 47.40% |

The audit identified the following answers that had been marked incorrect by strict scoring despite being numerically equivalent:

| Method | Strict-Scoring False Negatives |
|---|---:|
| Original Qwen | 19 |
| V7A | 18 |
| V7B | 18 |

The numerical-equivalence analysis increased the reported accuracy for all three methods, but it did not change the overall finding.

Both retry methods still performed below the original model.

This analysis was performed without changing the model predictions, saved retry responses, checkpoints, or original frozen scores.

## 7. Corrected Answers and Regressions

I also examined which answers improved or became incorrect after retrying.

The following results use numerical-equivalence scoring.

| Measurement | V7A | V7B |
|---|---:|---:|
| Questions retried | 100 | 100 |
| Incorrect answers corrected | 5 | 2 |
| Previously correct answers changed to incorrect | 32 | 48 |
| Net change in correct answers | -27 | -46 |

V7A corrected five incorrect answers but changed 32 previously correct answers into incorrect ones. This produced a net loss of 27 correct answers.

V7B corrected only two incorrect answers and introduced 48 regressions, resulting in a net loss of 46 correct answers.

These results helped identify a major limitation of the retry approach.

Even when the model received another opportunity to solve a question, it could replace an originally correct answer with an incorrect one.

The number of regressions was much larger than the number of corrections for both methods.

## 8. Statistical Comparison

I compared V7A and V7B using their question-level correctness outcomes under numerical-equivalence scoring.

The paired comparison showed:

| Measurement | Result |
|---|---:|
| Questions correct only under V7A | 44 |
| Questions correct only under V7B | 25 |
| Exact McNemar p-value | 0.02949349 |
| V7A advantage over V7B | 1.90 percentage points |

V7A achieved 49.30% accuracy compared with 47.40% for V7B.

The exact McNemar test indicated a difference between the two recorded methods at the conventional 0.05 level, without adjustment for multiple comparisons.

However, V7A was still 2.70 percentage points below the original Qwen baseline of 52.00%.

These comparisons should be interpreted cautiously. V7A and V7B selected different questions for retrying, and the selected groups had different initial correctness distributions.

The results therefore do not isolate whether arithmetic verification itself improved the model's reasoning.

They show that the verifier-prioritized selection procedure produced a better result than random selection in this experiment, while both methods remained below the original baseline.

## 9. Arithmetic Verifier Performance

The arithmetic verifier was used to identify responses that might contain calculation errors.

Under numerical-equivalence scoring, 480 of the original 1,000 model answers were incorrect.

The verifier flagged 28 responses, including 23 incorrect answers and five answers that were actually correct.

| Measurement | Result |
|---|---:|
| Incorrect baseline answers | 480 |
| Responses flagged | 28 |
| Incorrect answers among flagged | 23 |
| Correct answers among flagged | 5 |
| Error-detection precision | 82.14% |
| Error-detection recall | 4.79% |

The verifier had relatively high precision among the responses it flagged. Most flagged answers were incorrect.

However, its recall was low. It detected only 23 of the 480 incorrect baseline answers.

This is because the checker focuses on certain explicit arithmetic inconsistencies. It does not determine whether the model fully understood the word problem, selected the correct mathematical operations, or produced logically valid reasoning.

The verifier was therefore useful for identifying a small subset of potential errors, but it could not detect most incorrect answers.

## 10. Retry Response Format

I reviewed the 185 unique retry generations to check whether the model followed the requested reasoning format.

The audit found:

| Response Characteristic | Count |
|---|---:|
| Answer-only responses | 143 |
| Missing `FINAL_ANSWER` marker | 22 |
| Responses longer than 800 characters | 17 |

These characteristics are not necessarily mutually exclusive.

The model frequently returned a short answer instead of the requested step-by-step reasoning.

This limits what can be concluded from the retry experiment. Although the model was asked to solve the problem again, the responses did not consistently show an explicit reasoning process that could be inspected for corrections.

For that reason, V7 should be described as independent re-solving rather than a method that reliably repairs previous reasoning.

## 11. Interpretation of the Results

The V7 experiment showed that verifier-prioritized retry selection performed better than random retry selection when both methods were given the same retry budget.

However, neither method improved overall accuracy compared with the original Qwen model.

The main issue was not simply identifying which answers might be wrong. The retry procedure also needed to avoid changing answers that were already correct.

In V7A, five incorrect answers were corrected, but 32 correct answers became incorrect after retrying. Random retrying produced even more regressions.

The results suggest that selecting potentially incorrect answers is not sufficient when the second attempt can introduce additional errors.

This finding helped motivate the broader investigation into preserving useful reasoning while modifying only steps that may need improvement.

However, V7 did not test whether the complete student-aware KEEP/ADAPT/REMOVE training framework could improve accuracy. That question was explored separately in the later, limited KAR V2 experiment.

## 12. Reproducibility and Source Files

The main scripts and experimental artifacts are listed below.

### Dataset Preparation

**Dataset builder:**  
`src/build_v7_dataset.py`

**Dataset manifest:**  
`configs/gsm8k_v7_heldout1000_manifest_v1.json`

### Retry Selection and Evaluation

**Selection script:**  
`src/plan_v7_retry_selection.py`

**Retry evaluator:**  
`src/evaluate_v7_retries.py`

**Experimental protocol:**  
`configs/v7_protocol_v1.json`

**Retry selection plan:**  
`configs/v7_retry_selection_v1.json`

### Evaluation Results

**Original model:**  
`results/gsm8k_v7_heldout1000_original_qwen.json`

**V7A results:**  
`results/gsm8k_v7a_verifier_prioritized_100.json`

**V7B results:**  
`results/gsm8k_v7b_random_100.json`

**Original V7 summary:**  
`results/gsm8k_v7_summary_v1.json`

**Numerical-equivalence audit:**  
`results/gsm8k_v7_numeric_audit_v1.json`

**Numerical scoring script:**  
`src/analyze_v7_numeric.py`

### Individual Retry Checkpoints

The original individual retry-generation checkpoints were stored locally in:

`results/v7_retry_progress_v1/`

This directory should not be assumed to be part of the public GitHub repository unless its files have been committed.

The consolidated response archive is identified in Section 14.

The evaluation scripts include safeguards intended to prevent existing results from being overwritten.

I preserved the frozen outputs because replacing them during later evaluations would make it more difficult to trace how the original results were obtained.

## 13. Limitations

Several limitations affect how the V7 results should be interpreted.

1. **Dataset source:** The evaluation questions came from GSM8K's official training partition rather than the official test partition.

2. **Possible pretraining exposure:** Although the questions were held out from my project's earlier fine-tuning subsets, exposure during the original Qwen model's pretraining is unknown.

3. **Limited verifier coverage:** The arithmetic checker identified only a small fraction of the incorrect answers.

4. **Independent retries:** The retry procedure generated new solutions rather than repairing specific errors in the original reasoning.

5. **Secondary scoring analysis:** Numerical-equivalence scoring was introduced after the original frozen experiment. Both scoring versions are preserved.

6. **Exploratory comparisons:** The method comparisons were not designed to isolate every factor that might affect retry performance.

7. **Separate KAR experiments:** V7 did not evaluate KEEP/ADAPT/REMOVE training. The later approval-gated KAR V2 implementation was evaluated separately and should not be combined with the V7 results.

These limitations are important because the experiment does not establish that arithmetic verification improves general reasoning accuracy or that inference-time retrying improves the student's mathematical performance.

## 14. Archived Retry Responses

To support later analysis, the 185 unique retry generations were preserved in a consolidated JSONL archive:

`results/gsm8k_v7_retry_responses_v1.jsonl`

This file records the generated retry responses used in the experiment and supports the later scoring and format audits.

The original individual checkpoint files were retained without modification.

Keeping the generated responses separate from the scoring summaries allows the archived predictions to be examined without rerunning the model.

## 15. Final-Answer Consistency Audit

I also conducted a read-only audit of the 185 unique V7 retry responses to check for conflicting final answers within the same generated response.

The audit found:

| Measurement | Count |
|---|---:|
| Responses with multiple final-answer markers | 2 |
| Responses with conflicting final-answer markers | 1 |
| Responses where extraction disagreed with the last marker | 1 |

One example involved GSM8K question ID 5137.

The generated response contained an initial final-answer marker indicating `3`, followed by a later final-answer statement indicating `6`.

The correct reference answer was `5`.

Both values were incorrect.

This example shows that the model could produce conflicting final-answer statements within a single response. However, it does not establish that choosing a different extraction rule would improve the model's accuracy.

Only one of the 185 retry responses contained conflicting final-answer markers. These conflicts therefore cannot explain the substantial accuracy regressions observed in V7.

This audit was completed after the original experiment. It did not change the frozen results, numerical-equivalence scores, or saved model responses.
