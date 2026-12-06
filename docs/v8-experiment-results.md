# V8: Conservative Arithmetic Correction

## 1. Research Objective

For the V8 experiment, I investigated whether a conservative arithmetic correction method could improve the accuracy of the original Qwen2.5-0.5B-Instruct model without frequently changing answers that were already correct.

This experiment builds on what I observed in V7, where independent re-solving introduced more incorrect answers than it corrected.

Instead of asking the model to solve a question again, V8 examines its existing response and attempts to correct a specific arithmetic inconsistency when the required conditions are satisfied.

V8 operates after the model has generated its answer. It does not change model weights, require additional fine-tuning, or implement the complete KEEP/ADAPT/REMOVE (KAR) reasoning-distillation framework.

## 2. Arithmetic Correction Method

I implemented a deterministic correction algorithm that examines the model's generated reasoning and extracted numerical answer.

The algorithm only proposes a correction when all four conditions are satisfied:

1. Exactly one arithmetic inconsistency is detected in the response.
2. The flagged equation has a unique matching occurrence.
3. The extracted final answer matches the incorrect right-hand side of that equation.
4. Recalculating the equation produces a different, finite, nonnegative integer.

If any condition fails, the algorithm keeps the original answer.

This conservative approach is intended to avoid making changes when there is insufficient evidence that an arithmetic correction is appropriate.

The correction function does not receive the gold reference answer. Therefore, it cannot use the expected answer to decide which correction to apply.

**Implementation file:**

`src/v8_arithmetic_guard_v1.py`

**Frozen algorithm SHA256:**

`54b321987d0b4d58537b2004d5e271ddbbc9daf7e31b97c7ba6f2c855531932d`

The hash identifies the algorithm version used for the recorded experiment.

## 3. Exploratory Development Results

Before conducting the final V8 evaluation, I tested the correction approach on two datasets that had already been examined during earlier experiments.

| Dataset | Original Accuracy | With V8 | Net Change |
|---|---:|---:|---:|
| Development (500 questions) | 53.00% | 53.20% | +1 correct |
| V7 retrospective (1,000 questions) | 52.00% | 52.20% | +2 correct |

Across these datasets, the algorithm accepted nine correction candidates.

Of those nine changes:

- Three incorrect answers were corrected.
- No previously correct answers were changed to incorrect answers.
- Six accepted changes did not produce additional correct answers.

These initial results suggested that a more restricted correction procedure might reduce the regressions observed in V7.

However, both datasets had already been examined during development. I therefore treat these results as exploratory rather than independent validation of the correction method.

## 4. Frozen V8 Evaluation Setup

To evaluate the completed correction algorithm, I selected a new set of 1,000 GSM8K questions.

These questions came from the official GSM8K training partition. The selection excluded examples previously assigned to the project's training, validation, development, confirmation, and V7 evaluation subsets.

The dataset selection and evaluation settings were recorded in the following files:

**Dataset manifest:**  
`configs/gsm8k_v8_holdout1000_manifest_v1.json`

**Frozen evaluation protocol:**  
`configs/v8_protocol_v1.json`

### Evaluation Settings

| Setting | Value |
|---|---|
| Base model | Qwen/Qwen2.5-0.5B-Instruct |
| Evaluation questions | 1,000 |
| LoRA adapter | None |
| Decoding | Greedy |
| Maximum generated tokens | 512 |
| Correction method | Frozen deterministic V8 algorithm |
| Numerical scoring | Exact equality of finite Decimal values after removing thousands separators |

The evaluation used the original Qwen model without fine-tuning.

The correction algorithm operated on the generated responses and did not use gold answers when determining which corrections to apply.

No manually modified predictions or gold-answer-guided corrections were included in the evaluation.

Although this dataset was new to the project's experiments, it was selected from GSM8K's training partition rather than the official test partition. Possible exposure during the base model's original pretraining cannot be excluded.

## 5. V8 Evaluation Results

I evaluated the frozen V8 algorithm on all 1,000 selected questions.

The recorded results were:

| Measurement | Result |
|---|---:|
| Evaluation questions | 1,000 |
| Original answers correct under strict scoring | 501 |
| Original answers correct under numerical scoring | 513 |
| Original numerical accuracy | 51.30% |
| Correction candidates accepted | 7 |
| Incorrect answers corrected | 2 |
| Previously correct answers changed to incorrect | 0 |
| Accepted changes that remained incorrect | 5 |
| Final correct answers | 515 |
| Final accuracy | 51.50% |
| Net improvement | +2 correct |
| Accuracy increase | +0.20 percentage points |
| Exact McNemar p-value | 0.5000 |

The original model answered 513 questions correctly under numerical-equivalence scoring. After applying the V8 correction algorithm, the number increased to 515.

The difference between 501 strictly correct answers and 513 numerically correct answers comes from the scoring criteria, not from applying the V8 algorithm.

Of the seven accepted corrections, two produced the correct reference answer. The remaining five changed incorrect answers but did not make them correct.

No initially correct answer was changed to an incorrect answer in this evaluation.

Although the final accuracy increased from **51.30% to 51.50%**, the improvement was not statistically significant at the conventional 0.05 threshold.

The exact McNemar p-value was 0.5000.

## 6. Corrected Examples

Two of the accepted corrections successfully changed an incorrect answer into the correct reference answer.

| GSM8K Source Index | Original Answer | Corrected Answer | Reference Answer |
|---|---:|---:|---:|
| 5148 | 146 | 136 | 136 |
| 4135 | 30 | 40 | 40 |

In both cases, the corrected answer matched the reference answer.

The other five accepted corrections changed the numerical answer but did not solve the question correctly.

This is an important limitation of the approach. Even when the algorithm identifies and corrects an arithmetic inconsistency, the model's overall solution may still contain other errors.

Therefore, correcting a calculation does not necessarily mean the entire mathematical reasoning chain is correct.

## 7. Interpretation of the Results

The V8 experiment produced two additional correct answers out of 1,000 evaluation questions.

The improvement was small, but the behavior differed from what I observed in V7.

In V7, asking the model to solve questions again introduced substantial regressions. With V8, the correction algorithm made changes only when specific arithmetic conditions were satisfied.

In the recorded V8 evaluation, none of the previously correct answers became incorrect.

This suggests that conservative, rule-based corrections may be worth investigating as an alternative to unrestricted independent retries.

However, only seven corrections were accepted, and just two improved the final answer. The small number of accepted changes limits what can be concluded from this experiment.

The observed improvement was also not statistically significant.

For these reasons, I do not interpret the V8 results as proof that the method consistently improves mathematical reasoning accuracy or guarantees the preservation of correct answers.

V8 demonstrates the behavior of a limited inference-time correction method. It does not establish the effectiveness of the broader student-aware KEEP/ADAPT/REMOVE distillation framework, which was investigated separately.

## 8. Limitations

Several limitations affect how the V8 results should be interpreted.

1. **Dataset source:** The evaluation questions came from the official GSM8K training partition rather than its official test partition.

2. **Possible pretraining exposure:** Although the questions were held out from the project's earlier experimental subsets, I cannot rule out exposure during the Qwen model's original pretraining.

3. **Limited error detection:** The arithmetic checker can identify certain explicit calculation inconsistencies, but it cannot detect every type of mathematical or reasoning error.

4. **Correction does not guarantee accuracy:** Fixing one arithmetic equation does not necessarily correct the complete word-problem solution.

5. **Few accepted corrections:** Only seven corrections were accepted in the 1,000-question evaluation, and two improved the final answer.

6. **Statistical significance:** The observed increase of 0.20 percentage points was not statistically significant.

7. **Inference-time method:** V8 modifies model outputs rather than changing the model's training process or learned parameters.

The lack of observed regressions is encouraging, but it is limited to the questions and predictions evaluated in this experiment. It should not be interpreted as a guarantee that the correction algorithm will always preserve correct answers.

## 9. Reproducibility and Source Files

The frozen algorithm, dataset preparation scripts, and recorded evaluation results are maintained in the research repository.

### Correction Algorithm

**Frozen V8 implementation:**  
`src/v8_arithmetic_guard_v1.py`

**Algorithm SHA256:**  
`54b321987d0b4d58537b2004d5e271ddbbc9daf7e31b97c7ba6f2c855531932d`

### Dataset and Evaluation Scripts

**V8 dataset builder:**  
`src/build_v8_holdout.py`

**Baseline evaluator:**  
`src/evaluate_validation.py`

**V8 results evaluator:**  
`src/evaluate_v8_results.py`

**Dataset manifest:**  
`configs/gsm8k_v8_holdout1000_manifest_v1.json`

**Frozen protocol:**  
`configs/v8_protocol_v1.json`

### Recorded Evaluation Results

**Original Qwen baseline:**  
`results/gsm8k_v8_holdout1000_original_qwen.json`

**V8 corrected results:**  
`results/gsm8k_v8_holdout1000_guarded_v1.json`

**Corrected-results SHA256:**

`47e9d8afd9b592baf2079ecc1c56e936902c98db3ee6bab40b9e70ed60809949`

The original evaluation results and corrected output files were preserved.

The V8 results evaluator includes a safeguard that prevents an existing output file from being overwritten.

This allows the recorded evaluation to remain available for later verification without replacing the original experimental evidence.

The saved results should be reviewed alongside the frozen protocol and implementation to understand exactly how the correction method was evaluated.
