# Student-Aware KEEP/ADAPT/REMOVE (KAR) Framework

## 1. Research Objective

This project investigates student-aware step-level reasoning
distillation for small language models.

Instead of always transferring an entire reference reasoning
chain unchanged, the proposed framework considers the
student model's ability to learn individual reasoning steps.

The objective is to selectively preserve, adapt, or remove
steps while protecting essential mathematical reasoning
and the original final answer.

The current experiments use GSM8K reference reasoning.
A separate teacher model was not used to generate these
training chains.

## 2. Student-Aware Step Analysis

Each reasoning chain is divided into individual steps.

The student model's average token-level negative
log-likelihood (NLL) is used to measure how predictable
each step is under the student.

For reasoning step j of example i:

    NLL(i,j) = -(1/n) * sum(log P_student(token_t | context_t))

A lower NLL indicates greater student predictability.
A higher NLL indicates greater difficulty predicting the step.

NLL is not a direct measure of mathematical correctness,
semantic importance, or downstream learning benefit.

The proposed framework also considers dependencies
between reasoning steps. These dependency relationships
are currently heuristic rather than fully proven.

## 3. KEEP / ADAPT / REMOVE Decisions

### KEEP

Preserve the original reasoning step.

KEEP is the conservative default when a modification is
unnecessary, unsupported, unapproved, or unsafe.

Essential reasoning must not be removed merely because
the student finds it difficult.

### ADAPT

Replace a reasoning step with a candidate rewrite
intended to improve student compatibility.

The tested implementation requires evidence of lower
student step-level NLL, structural safeguards, and an
explicit approval matching the candidate rewrite.

A lower NLL alone does not establish mathematical or
semantic equivalence.

Candidates without the required approval remain unchanged.

### REMOVE

Omit a redundant or nonessential reasoning step only
when the applicable validation requirements are satisfied.

The tested V2 dataset contains one applied removal.

The implementation does not establish general automatic
proof that arbitrary reasoning steps can safely be removed.

## 4. Conceptual Decision Policy

The proposed policy considers two separate properties:

1. Student difficulty, estimated using step-level NLL.
2. Step necessity, estimated through reasoning dependencies.

Conceptually:

- Necessary and student-compatible: KEEP.
- Necessary but difficult: consider ADAPT and validate.
- Redundant or unnecessary: consider REMOVE and validate.
- Failed validation or insufficient evidence: KEEP.

This is the proposed decision policy, not a claim that
a fully automated dependency classifier or optimal NLL
threshold has been established.

## 5. Validation and Safety

The implemented pipeline includes conservative safeguards:

- Preserve original questions and final answers.
- Check step alignment before transformation.
- Require reviewed approvals for tested transformations.
- Use SHA256 identifiers to bind approvals to content.
- Reject invalid or unmatched approvals.
- Preserve unrelated reasoning steps.
- Record applied actions and modification decisions.
- Maintain an adaptation review queue.

Matching mathematical tokens is a necessary safeguard
in the tested adaptation workflow, but does not constitute
a proof of semantic equivalence.

## 6. Verified V2 Integration Results

Training examples: 1,024

Applied actions:

| Action | Count |
|---|---:|
| KEEP | 3,712 |
| ADAPT | 5 |
| REMOVE | 1 |
| Total reasoning steps | 3,718 |

Modified examples: 6
Unchanged examples: 1,018

Modified dataset IDs:

922, 2416, 3208, 4126, 4638, 4998

Six adaptations were identified as eligible.
Five were approved and applied.
One remained awaiting approval.

The STEP 144 integration test verified:

- Original final-answer preservation.
- Preservation of unrelated reasoning.
- Expected action counts.
- Rejection of a deliberately corrupted ADAPT approval.
- No invalid output files from the negative safety test.

Integration test:

    tests/step144_v2_integration.sh

## 7. V2 Training and Evaluation

Student model:

    Qwen/Qwen2.5-0.5B-Instruct

Training dataset:

    results/kar_training_v2_step146.jsonl

Training audit:

    results/kar_training_v2_step146_audit.json

Trained adapter:

    checkpoints/gsm8k_kar_v2_1024_lr5e5_stevens

Recorded average training loss: 0.5178

STEP 148 evaluation: 1,319 GSM8K questions

| Model | Correct | Accuracy |
|---|---:|---:|
| Original student, STEP 148 | 494 | 37.45% |
| V2 KAR LoRA, STEP 148 | 384 | 29.11% |

The V2 model was 8.34 percentage points below the
original student in this evaluation.

Other historical baseline runs reported different
original-student counts. Those differences require
evaluation-consistency review before combining results.

Evaluation artifact:

    results/kar_v2_gsm8k_step148.json

## 8. Interpretation and Limitations

The current results demonstrate implementation feasibility
for the tested KEEP, ADAPT, and REMOVE operations.

They do not demonstrate improved held-out answer accuracy.

Important limitations include:

- Only six of 1,024 training examples were modified.
- Only one removal was applied.
- Adaptation approval involved manual review.
- Reasoning dependencies remain heuristic.
- Mathematical-token preservation is not semantic proof.
- Evaluation baseline differences need reconciliation.
- Performance has not been established across multiple seeds.

These limitations must be reported transparently in the
research paper.

## 9. Reproducibility and Source Files

Key implementation:

    src/build_kar_training_data_v2.py

Related validation and student analysis:

    src/kar_equation_validator_v1.py
    src/kar_variable_bindings_v1.py
    src/compare_adaptation_nll_v5_safe.py

Approval inputs:

    configs/kar_adaptation_approvals_v2.json
    configs/kar_removal_approvals_v1.json

Training and evaluation:

    src/train_full_cot.py
    src/evaluate_full_cot.py

Run the integration test:

    bash tests/step144_v2_integration.sh

This documentation describes the tested V2 research
milestone. Additional claims about automatic dependency
verification or improved accuracy require further evidence.

## 10. Research Contribution

The primary contribution is a student-aware framework
for step-level reasoning transformation with explicit
KEEP, ADAPT, and REMOVE actions.

The implemented system integrates student NLL evaluation,
candidate adaptation, approval controls, conservative
removal, audit logging, and validation testing.

The results support the feasibility of this conservative
transformation workflow, while showing that the tested
V2 configuration did not improve downstream accuracy.
