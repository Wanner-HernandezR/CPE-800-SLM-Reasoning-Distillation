# Student-Aware KEEP/ADAPT/REMOVE (KAR) Framework

## 1. Research Objective

My research focuses on student-aware step-level reasoning distillation for small language models. The main idea is to investigate whether a student model can benefit from reasoning steps that are selected or modified based on its learning capabilities, rather than always learning from the complete reasoning chain.

To explore this, I developed a framework that considers three possible actions for each reasoning step: **KEEP, ADAPT, or REMOVE**. The goal is to preserve necessary reasoning, modify steps that may be difficult for the student to learn, and remove unnecessary steps when it is safe to do so.

For this project, I used reference reasoning from the GSM8K dataset. I did not use a separate teacher model to generate new reasoning chains.

I implemented and evaluated a limited version of this framework, referred to as KAR V2. The broader goal of automatically identifying and validating reasoning dependencies remains an area for further research.

## 2. Student-Aware Step Analysis

The first part of the framework involves dividing each reasoning chain into individual steps and examining how difficult those steps are for the student model to predict.

I used the student's average token-level negative log-likelihood (NLL) as a measure of step predictability.

For reasoning step *j* in example *i*, the average NLL is calculated as:

`NLL(i,j) = -(1/n) × Σ log P_student(token_t | context_t)`

Here, *n* represents the number of tokens in the reasoning step.

A lower NLL means the student model predicts the step more easily, while a higher NLL suggests the step is more difficult for the model to predict.

However, NLL does not tell us whether a reasoning step is mathematically correct, necessary for solving the problem, or useful for improving final-answer accuracy.

The framework also considers dependencies between reasoning steps. For example, a calculation may be needed to complete a later step, even if the student finds the calculation difficult. These dependencies are currently identified through heuristic checks rather than a complete mathematical proof.

## 3. KEEP, ADAPT, and REMOVE Decisions

The framework considers three actions when deciding how a reasoning step should be handled during training.

### KEEP

KEEP preserves the original reasoning step without modification.

This is the default action when a step does not need to be changed or when there is not enough evidence to support a safe modification.

A step should not be removed simply because the student has difficulty predicting it. If later reasoning depends on that information, preserving the step may be necessary.

### ADAPT

ADAPT replaces an original reasoning step with a candidate rewrite intended to make the step easier for the student model to predict.

In the tested implementation, a candidate adaptation must show a reduction in student step-level NLL, satisfy the required structural checks, and receive explicit approval before it can be included in the training dataset.

Lower NLL alone is not enough to confirm that a rewritten step has the same mathematical meaning as the original.

If an adaptation does not meet the requirements or has not been approved, the original step is kept.

### REMOVE

REMOVE is used when a reasoning step appears unnecessary and can be omitted without violating the applicable validation checks.

This action requires additional caution because removing a step could affect calculations or information needed later in the reasoning chain.

The KAR V2 experiment included one approved removal.

Although this demonstrates that the tested pipeline can apply a removal, it does not establish that arbitrary reasoning steps can be identified and removed safely without manual review.

## 4. Conceptual Decision Policy

The proposed decision policy considers two main factors:

1. **Student difficulty:** How difficult the reasoning step is for the student to predict, estimated using step-level NLL.
2. **Step necessity:** Whether the information in the step is needed for later reasoning.

Based on these factors, the framework follows a general decision process:

| Condition | Proposed Action |
|---|---|
| Necessary and manageable for the student | KEEP |
| Necessary but difficult for the student | Consider ADAPT |
| Redundant or unnecessary | Consider REMOVE |
| Modification fails validation or lacks approval | KEEP |

This policy describes the intended approach to student-aware reasoning selection.

The current implementation applies conservative checks and explicit approvals. It does not include a fully automated method for proving reasoning dependencies or identifying an optimal NLL threshold.

## 5. Validation and Safety Checks

One of my main concerns during implementation was preventing a reasoning modification from changing the original problem or introducing an unsupported calculation.

For this reason, the KAR V2 pipeline includes several safeguards:

- Preserving the original questions and final answers.
- Checking reasoning-step alignment before making changes.
- Requiring explicit approvals for adaptations and removals.
- Using SHA256 identifiers to match approvals with the intended content.
- Rejecting invalid or unmatched approvals.
- Keeping unrelated reasoning steps unchanged.
- Recording the actions applied to each training example.
- Maintaining a review queue for adaptation candidates that have not been approved.

The adaptation workflow also checks mathematical tokens when evaluating candidate rewrites.

These checks help reduce the risk of unintended changes, but they do not guarantee that two reasoning steps have identical mathematical or semantic meaning.

## 6. KAR V2 Integration Test Results

I tested the KAR V2 implementation using 1,024 GSM8K training examples containing 3,718 reasoning steps.

The final dataset contained the following actions:

| Action | Number of Steps |
|---|---:|
| KEEP | 3,712 |
| ADAPT | 5 |
| REMOVE | 1 |
| **Total** | **3,718** |

Of the 1,024 training examples, six were modified and 1,018 remained unchanged.

The modified dataset IDs were:

`922, 2416, 3208, 4126, 4638, 4998`

Six adaptation candidates were identified as eligible for consideration. Five received approval and were applied, while one remained in the review queue.

### Integration Test Verification

I ran the STEP 144 integration test to confirm that the implementation applied the expected changes without affecting unrelated information.

The test confirmed that:

- All original final answers were preserved.
- Reasoning unrelated to the approved changes remained unchanged.
- The final KEEP, ADAPT, and REMOVE counts matched the expected results.
- A deliberately corrupted ADAPT approval was rejected.
- The negative safety test did not create invalid training files.

The integration test completed successfully with exit code 0.

Test script:

`tests/step144_v2_integration.sh`

These results confirm that the tested transformations and safeguards behaved as expected. They do not prove that every possible reasoning modification would be valid.

## 7. KAR V2 Training and Evaluation

After constructing the transformed training dataset, I used it to fine-tune the student model with Low-Rank Adaptation (LoRA).

### Model and Training Files

**Student model:** `Qwen/Qwen2.5-0.5B-Instruct`

**Training dataset:** `results/kar_training_v2_step146.jsonl`

**Training audit:** `results/kar_training_v2_step146_audit.json`

**Trained adapter:** `checkpoints/gsm8k_kar_v2_1024_lr5e5_stevens`

**Recorded average training loss:** 0.5178

### GSM8K Evaluation

I evaluated the saved KAR V2 model on the 1,319 questions in the official GSM8K test set.

The recorded STEP 148 results were:

| Model | Correct Answers | Accuracy |
|---|---:|---:|
| Original Qwen student | 494/1,319 | 37.45% |
| KAR V2 LoRA student | 384/1,319 | 29.11% |

The KAR V2 model scored **8.34 percentage points below the original student**.

This means that although the training pipeline was implemented and evaluated, the resulting model did not show an improvement in final-answer accuracy.

Earlier experiments recorded different original-student baseline counts. I have kept those results separate because the differences in saved model predictions have not been fully reconciled.

The evaluation results are preserved in:

`results/kar_v2_gsm8k_step148.json`

## 8. Interpretation and Limitations

The KAR V2 experiment shows that the proposed reasoning-step actions can be incorporated into a training-data transformation workflow. I was able to generate the modified dataset, apply validation checks, train a LoRA model, and evaluate the saved model.

However, the experiment did not improve held-out GSM8K accuracy.

One important limitation is that only six of the 1,024 training examples were modified. Most of the training data remained unchanged, making it difficult to determine the effect of the modified reasoning steps separately from the effect of fine-tuning.

Other limitations include:

- Only one REMOVE action was applied.
- Adaptation and removal decisions required explicit approval.
- Reasoning dependencies were evaluated using heuristic checks.
- Preserving mathematical tokens does not guarantee semantic equivalence.
- Differences between historical baseline runs still require further investigation.
- The evaluation has not been repeated across multiple random seeds.

The experiment also relies on student NLL to identify difficult reasoning steps. Although NLL is useful for measuring predictability, it does not establish whether a change will improve reasoning accuracy.

These limitations are important when interpreting the results and will be considered in the final research paper.

## 9. Reproducibility and Source Files

The code, training artifacts, and recorded evaluation results are maintained in the GitHub repository.

The main KAR V2 implementation is located at:

`src/build_kar_training_data_v2.py`

Supporting validation and student-analysis files include:

- `src/kar_equation_validator_v1.py`
- `src/kar_variable_bindings_v1.py`
- `src/compare_adaptation_nll_v5_safe.py`

The approval configurations are stored in:

- `configs/kar_adaptation_approvals_v2.json`
- `configs/kar_removal_approvals_v1.json`

The model training and evaluation scripts are:

- `src/train_full_cot.py`
- `src/evaluate_full_cot.py`

To run the KAR V2 integration test:

```bash
bash tests/step144_v2_integration.sh
```

The required GSM8K training dataset can be reconstructed using the repository's dataset manifest and reconstruction script.

Additional instructions for preparing the environment, reconstructing datasets, and evaluating the trained model are available in [Professor Verification and Reproducibility](docs/PROFESSOR_REPRODUCIBILITY.md).

The saved LoRA adapter is included in the repository, so retraining is not required to test the existing model.

## 10. Research Contribution

The main contribution of this project is the design and experimental implementation of a student-aware framework for selecting and modifying individual reasoning steps during distillation.

Rather than treating every reasoning step equally, the framework considers the student's ability to predict each step and whether that step is necessary for the remaining solution.

The KAR V2 implementation brings together student NLL analysis, candidate adaptation, explicit approvals, conservative step removal, validation checks, and audit records.

The experiments demonstrate that this limited workflow can be implemented and used for model training. However, they also show that applying a small number of reasoning modifications does not necessarily improve downstream performance.

Further research is needed to evaluate more adaptations, strengthen dependency validation, and determine whether student-aware reasoning selection can improve accuracy or training efficiency.
