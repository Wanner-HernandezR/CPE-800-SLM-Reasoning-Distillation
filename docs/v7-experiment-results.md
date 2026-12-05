# V7: Verifier-Prioritized Independent Re-Solving

## 1. Research Objective

V7 investigates whether prioritizing arithmetic-inconsistent
responses for independent re-solving produces better final
accuracy than randomly selecting responses for re-solving.

This experiment uses the original, untuned
Qwen/Qwen2.5-0.5B-Instruct model.

V7 is an inference-time selection experiment, not an
implementation of the complete proposed Keep/Adapt/Remove
reasoning-distillation framework.

## 2. Dataset

- Source: openai/gsm8k, main, train partition
- Evaluation examples: 1,000
- Dataset-selection seed: 20261204
- Previously allocated project examples excluded: 2,124
- Eligible candidate pool: 5,349
- Detected overlap with inspected historical questions: 0

Dataset:
data/processed/gsm8k_v7_heldout1000_v1.jsonl

Manifest:
configs/gsm8k_v7_heldout1000_manifest_v1.json

Dataset SHA256:
0229026279079f0b56aac972dc2182f1f64eb7a69376e329a7c05896d95810e0

This is a project-held-out subset of the GSM8K training
partition, not the official GSM8K test split.
Base-model pretraining exposure cannot be ruled out.

## 3. Frozen Experimental Protocol

Protocol:
configs/v7_protocol_v1.json

Selection plan:
configs/v7_retry_selection_v1.json

Protocol and dataset design were committed before V7
model evaluation.

- Model: Qwen/Qwen2.5-0.5B-Instruct
- LoRA adapter: None
- Decoding: Greedy
- Maximum new tokens: 512
- Retry-selection seed: 20261205
- Retry budget: 100 per method
- Same retry prompt across both methods
- Gold answers excluded from retry selection

Methods:

Original:
No retry; retain the initial model answer.

V7A:
Prioritize arithmetic-verifier-flagged responses.
Fill any remaining retry slots randomly from unflagged
responses.

V7B:
Randomly select 100 questions for retry.

The retry prompt requested an independent solution.
It did not provide the initial answer, previous reasoning,
arithmetic flags, or explicit correction feedback.

## 4. Retry Selection

Of 1,000 baseline responses, the verifier flagged 28.

V7A:
- 28 verifier-flagged questions
- 72 randomly selected unflagged questions
- 100 total retries

V7B:
- 100 randomly selected questions
- 1 verifier-flagged question among those selected

Selection overlap:
- 15 questions selected by both methods
- 185 unique retry generations

Shared questions reused the same generated retry response.

## 5. Original Frozen Scoring

The initial scoring compared extracted answers against
gold-answer strings.

| Method | Correct | Accuracy |
|---|---:|---:|
| Original Qwen | 501/1000 | 50.10% |
| V7A | 475/1000 | 47.50% |
| V7B | 456/1000 | 45.60% |

The original frozen result files were preserved unchanged.

## 6. Numerical-Equivalence Secondary Analysis

An additional audit identified numerically equivalent
answers that failed strict string comparison.

Examples include "80.00" versus "80".

The secondary analysis compares finite Decimal values,
after removing thousands separators.

| Method | Correct | Accuracy |
|---|---:|---:|
| Original Qwen | 520/1000 | 52.00% |
| V7A | 493/1000 | 49.30% |
| V7B | 474/1000 | 47.40% |

Strict-scoring false negatives:
- Original: 19
- V7A: 18
- V7B: 18

The secondary analysis did not modify original predictions,
checkpoints, or frozen scores.

## 7. Corrections and Regressions

Under numerical-equivalence scoring:

| Measurement | V7A | V7B |
|---|---:|---:|
| Retried | 100 | 100 |
| Incorrect answers corrected | 5 | 2 |
| Correct answers regressed | 32 | 48 |
| Net change | -27 | -46 |

Both retry methods reduced overall accuracy relative
to the original model.

## 8. Paired Statistical Comparison

Under numerical-equivalence scoring:

- V7A-only correct: 44 questions
- V7B-only correct: 25 questions
- Exact McNemar p-value: 0.02949349

V7A exceeded V7B by 1.90 percentage points.

However, V7A remained 2.70 percentage points below
the original model.

These are exploratory, unadjusted comparisons.
V7A and V7B selected different question sets,
which had different initial correctness distributions.

The observed difference does not isolate the causal
effect of arithmetic verification on reasoning quality.

## 9. Arithmetic Verifier Performance

Under numerical-equivalence scoring:

- Baseline incorrect answers: 480
- Verifier-flagged questions: 28
- Incorrect answers among flagged: 23
- Correct answers among flagged: 5
- Error-detection precision: 82.14%
- Error-detection recall: 4.79%

The checker detects certain explicit arithmetic
inconsistencies. It does not comprehensively validate
word-problem semantics or reasoning correctness.

## 10. Retry Response Format Audit

Across 185 unique retry generations:

- Answer-only responses: 143
- Missing FINAL_ANSWER marker: 22
- Responses longer than 800 characters: 17

The model frequently failed to produce the requested
step-by-step reasoning format.

The retry procedure therefore should not be described
as consistently performing explicit reasoning correction.

## 11. Interpretation

Verifier-prioritized independent re-solving performed
better than random re-solving under equal retry budgets.

Neither method improved accuracy over the original model.

The results indicate that selecting potentially erroneous
answers is insufficient when the retry procedure itself
introduces substantial regressions.

These findings motivate research on preserving correct
reasoning while selectively modifying problematic steps.

They do not establish an accuracy improvement for the
proposed full student-aware distillation framework.

## 12. Reproducibility and Source Files

Dataset builder:
src/build_v7_dataset.py

Selection implementation:
src/plan_v7_retry_selection.py

Retry evaluator:
src/evaluate_v7_retries.py

Numerical scoring analysis:
src/analyze_v7_numeric.py

Baseline:
results/gsm8k_v7_heldout1000_original_qwen.json

V7A:
results/gsm8k_v7a_verifier_prioritized_100.json

V7B:
results/gsm8k_v7b_random_100.json

Primary V7 summary:
results/gsm8k_v7_summary_v1.json

Secondary numerical analysis:
results/gsm8k_v7_numeric_audit_v1.json

Individual retry generation records:
results/v7_retry_progress_v1/

The evaluation scripts contain non-overwrite safeguards.
Existing output files should not be deleted or replaced
merely to rerun an analysis.

## 13. Limitations

1. The dataset originates from GSM8K's training partition.
2. Exposure during base-model pretraining is unknown.
3. The arithmetic verifier has low error-detection recall.
4. Independent re-solving is not targeted reasoning repair.
5. Numerical-equivalence scoring was introduced as a
   secondary audit after the primary experiment.
6. Several method comparisons are exploratory.
7. Full Keep/Adapt/Remove training was not evaluated.

## 14. Archived Retry Responses

The 185 unique retry-generation records are also preserved in:

results/gsm8k_v7_retry_responses_v1.jsonl

This archive retains the full generated responses for
reproducibility and scoring audits.

The original individual checkpoint files remain unchanged.

## 15. Final-Answer Consistency Audit

An additional read-only audit examined 185 unique V7 retry responses.

- Multiple final-answer markers: 2 responses
- Conflicting final-answer markers: 1 response
- Extraction disagreement with the last marker: 1 response

Question 5137 contained an initial final-answer marker of 3
and a later final-answer statement of 6. The gold answer was 5.

Both extracted candidates were incorrect.

This demonstrates an answer-consistency failure but does not
establish that correcting the extraction rule would improve
the overall model accuracy.

Only 1 of 185 retry responses contained conflicting
final-answer markers. Therefore, marker conflicts cannot
explain the substantial accuracy regressions observed
in V7.

This audit was conducted after the frozen experiment and
does not modify its original or secondary scoring results.
