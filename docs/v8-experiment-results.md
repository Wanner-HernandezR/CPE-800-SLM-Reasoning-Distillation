# V8: Conservative Arithmetic Correction

## 1. Research Objective

V8 investigates whether a conservative deterministic
arithmetic correction mechanism can improve the accuracy
of the original Qwen2.5-0.5B-Instruct model while
preserving previously correct answers.

V8 performs inference-time output post-processing.
It does not update model weights or implement the
complete proposed Keep/Adapt/Remove framework.

## 2. Correction Method

The algorithm examines the model's generated response
and extracted numerical answer.

A replacement is proposed only when:

1. Exactly one arithmetic inconsistency is detected.
2. The flagged equation has a unique matching occurrence.
3. The extracted final answer equals the incorrect
   right-hand side of the equation.
4. Recalculation produces a different, finite,
   nonnegative integer.

Otherwise, the original answer is preserved.

The correction function does not receive gold answers.

Implementation:
src/v8_arithmetic_guard_v1.py

Algorithm SHA256:
54b321987d0b4d58537b2004d5e271ddbbc9daf7e31b97c7ba6f2c855531932d

## 3. Exploratory Development Results

| Dataset | Baseline | V8 | Net Change |
|---|---:|---:|---:|
| Development (500) | 53.00% | 53.20% | +1 |
| V7 retrospective (1000) | 52.00% | 52.20% | +2 |

Across these two previously examined datasets:

- Accepted candidates: 9
- Incorrect answers corrected: 3
- Correct answers regressed: 0

These findings are exploratory and were used during
development of the correction strategy.

They are not independent validation results.

## 4. Frozen V8 Evaluation

A new set of 1,000 questions was selected from the
GSM8K training partition.

The dataset excluded the previously allocated project
training, validation, development, confirmation, and
V7 evaluation examples.

Dataset manifest:
configs/gsm8k_v8_holdout1000_manifest_v1.json

Frozen protocol:
configs/v8_protocol_v1.json

Baseline model:
Qwen/Qwen2.5-0.5B-Instruct

LoRA adapter:
None

Decoding:
Greedy

Maximum new tokens:
512

Numerical scoring:
Exact equality of finite Decimal values after removing
thousands separators.

No manually modified predictions or gold-answer-guided
corrections were used.

## 5. Independent V8 Evaluation Results

| Measurement | Result |
|---|---:|
| Evaluation examples | 1000 |
| Original strict correct | 501 |
| Original numerically correct | 513 |
| Original numeric accuracy | 51.30% |
| Correction candidates accepted | 7 |
| Incorrect answers corrected | 2 |
| Correct answers regressed | 0 |
| Accepted changes remaining incorrect | 5 |
| Final numerically correct | 515 |
| Final accuracy | 51.50% |
| Net change | +2 |
| Accuracy difference | +0.20 percentage points |
| Exact McNemar p-value | 0.5000 |

The improvement is not statistically significant
at the conventional 0.05 threshold.

## 6. Corrected Examples

Two accepted corrections produced the reference answer:

| Source Index | Original | Corrected | Gold |
|---|---:|---:|---:|
| 5148 | 146 | 136 | 136 |
| 4135 | 30 | 40 | 40 |

Five additional corrections changed an incorrect
answer to another incorrect answer.

No initially correct answer was changed in this
evaluation.

## 7. Interpretation

The frozen V8 correction algorithm produced two
additional correct answers on 1,000 evaluation questions.

Unlike the unrestricted retry methods investigated
in V7, V8 introduced no observed regressions in
this evaluation.

However, the number of accepted corrections was small,
and the accuracy improvement was not statistically
significant.

The results suggest that conservative arithmetic
post-processing merits further study, especially
when preserving correct responses is important.

They do not establish a general accuracy advantage
or validate the complete student-aware
Keep/Adapt/Remove distillation framework.

## 8. Limitations

1. Evaluation examples originate from the GSM8K
   training partition, not the official test split.
2. Base-model pretraining exposure cannot be excluded.
3. The arithmetic verifier detects only a small
   subset of possible reasoning errors.
4. Correcting an equation does not necessarily
   correct the word-problem solution.
5. The independent evaluation showed only two
   additional correct answers.
6. The reported improvement was not statistically
   significant.
7. The algorithm changes outputs, not trained weights.

## 9. Reproducibility

Frozen correction algorithm:
src/v8_arithmetic_guard_v1.py

V8 dataset builder:
src/build_v8_holdout.py

Baseline evaluator:
src/evaluate_validation.py

V8 results evaluator:
src/evaluate_v8_results.py

Original baseline results:
results/gsm8k_v8_holdout1000_original_qwen.json

V8 corrected results:
results/gsm8k_v8_holdout1000_guarded_v1.json

Corrected-results SHA256:
47e9d8afd9b592baf2079ecc1c56e936902c98db3ee6bab40b9e70ed60809949

The original evaluation outputs are preserved.
The results evaluator refuses to overwrite an
existing output file.
