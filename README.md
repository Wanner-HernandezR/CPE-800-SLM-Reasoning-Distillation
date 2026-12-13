# Student-Aware Step-Level Reasoning Distillation for Small Language Models

**Stevens Institute of Technology — CPE 800 Research Project**  
**Final report deadline:** December 15, 2026

## Project Overview

This repository contains the code, experiments, and results from my CPE 800 research project at Stevens Institute of Technology.

My research focuses on how small language models learn mathematical reasoning and whether reasoning steps can be selected or modified based on the student model's learning capabilities.

Instead of always training on a complete reference reasoning chain, I investigated whether individual steps could be preserved, adapted, or removed according to their difficulty and importance to the solution.

I used Qwen2.5-0.5B-Instruct and the Grade School Math 8K (GSM8K) dataset to explore this question. The experiments include baseline evaluation, Chain-of-Thought (CoT) fine-tuning, student-aware loss weighting, step-level negative log-likelihood (NLL) analysis, inference-time retry strategies, arithmetic correction, and a limited KEEP/ADAPT/REMOVE (KAR) implementation.

The training experiments used reference reasoning from GSM8K. I did not generate new reasoning chains using a separate teacher model.

The completed KAR V2 experiment was implemented and evaluated, but it did not improve test accuracy over the original student model. I have preserved the results, including experiments that did not produce improvements.

<!-- professor-verification-start -->
## Professor Verification — KAR V2

**Last verified:** December 6, 2026

The conservative KAR V2 implementation was tested using 1,024 training examples containing 3,718 reasoning steps.

The final training dataset contained:

| Action | Number of Steps |
|---|---:|
| KEEP | 3,712 |
| ADAPT | 5 |
| REMOVE | 1 |
| **Total** | **3,718** |

Six training examples were modified, while 1,018 remained unchanged.

I successfully tested dataset reconstruction against the recorded SHA256 checksums, ran the KAR V2 integration test, and loaded the saved adapter produced by low-rank adaptation (LoRA) fine-tuning for a five-question inference check.

The archived full GSM8K evaluation recorded:

| Model | Correct Answers | Accuracy |
|---|---:|---:|
| Original Qwen student | 494/1,319 | 37.45% |
| KAR V2 LoRA student | 384/1,319 | 29.11% |

The KAR V2 model scored 8.34 percentage points below its paired original-student baseline.

These full-test results are preserved in the repository. I verified the smaller inference test again on December 6, but I have not independently rerun all 1,319 questions in the merged review worktree.

The implementation uses explicit approvals and validation checks. It does not provide fully automated verification of reasoning dependencies or guarantee mathematical equivalence for arbitrary modifications.

For setup instructions, dataset reconstruction, integration testing, and saved-model evaluation, see the [Professor Verification and Reproducibility Guide](docs/PROFESSOR_REPRODUCIBILITY.md).
<!-- professor-verification-end -->

## Research Question

The main research question is:

**Can reasoning steps be selected or adapted based on the capabilities of a small student model, rather than always transferring the complete reference reasoning chain?**

This question came from my review of recent reasoning-distillation research, which suggests that longer or more detailed reasoning does not always provide better training supervision for smaller models.

The challenge is deciding which steps are useful, which are difficult for the student to learn, and whether a modification can be made without changing the mathematical meaning of the solution.

## Research Approach

### Student-Aware Reasoning Analysis

The proposed framework examines reasoning at the individual-step level rather than treating every complete solution as a single unit.

For example, a reasoning chain can be divided into:

`Step 1 → Step 2 → Step 3 → Step 4 → Step 5`

Each step can then be examined to estimate how difficult it is for the student model to predict.

I used student NLL as one measure of this difficulty. A lower NLL indicates that the student predicts the step more easily, while a higher NLL suggests greater prediction difficulty.

However, NLL does not establish whether a step is mathematically correct or necessary for solving the problem.

The broader KAR framework considers both student difficulty and dependencies between reasoning steps.

### KEEP, ADAPT, and REMOVE

The framework considers three possible actions:

- **KEEP:** Preserve the original reasoning step.
- **ADAPT:** Replace a step with a reviewed candidate rewrite intended to make it easier for the student to predict.
- **REMOVE:** Omit a step when the applicable checks and approvals support its removal.

KEEP is the default action when there is insufficient evidence that a modification is safe.

The implemented KAR V2 pipeline uses explicit approvals, structural checks, content hashes, and audit records before applying changes.

This is a limited implementation of the broader proposed framework. Fully automated dependency verification and unrestricted removal have not been established.

For the detailed methodology, see [KAR Framework](docs/KAR_FRAMEWORK.md).

## Experimental Setup

The main training experiments used the following configuration:

| Component | Configuration |
|---|---|
| Student model | Qwen/Qwen2.5-0.5B-Instruct |
| Benchmark | GSM8K |
| Training examples | 1,024 |
| Held-out validation examples | 100 |
| Official test questions | 1,319 |
| Fine-tuning method | LoRA |
| Reasoning supervision | GSM8K reference solutions |

The original model was evaluated before fine-tuning. I then investigated Full-CoT training, student-aware loss weighting, candidate reasoning-step adaptation, and the later KAR V2 implementation.

The V7 and V8 experiments were separate inference-time investigations rather than LoRA training experiments.

## Step-Level Student Analysis

I analyzed 1,024 training questions using the original student model.

A total of 3,718 reasoning steps received NLL scores.

The initial classifications were:

| Classification | Number of Steps |
|---|---:|
| KEEP | 2,599 |
| ADAPT_CANDIDATE | 828 |
| KEEP_REVIEW | 291 |
| **Total** | **3,718** |

These were preliminary step classifications, not the final actions applied during KAR V2 training.

The initial analysis identified potentially difficult or review-worthy steps. The later KAR V2 implementation required additional validation and explicit approvals before modifying the training data.

This is why the final KAR V2 dataset contained only five adaptations and one removal.

The dependency relationships identified during the analysis remain heuristic rather than mathematically proven.

### Early Six-Rewrite Pilot

In an early adaptation pilot, I evaluated six conservative reasoning-step rewrites.

All six produced lower student step-level NLL than their original versions, with an average change of approximately -0.640.

However, the generator covered only six of the 828 adaptation candidates, or approximately 0.72%.

Some of the proposals also required further semantic review.

The reduction in NLL indicated improved step predictability for those candidates, but it did not demonstrate improved final-answer accuracy.

### Separate 140-Candidate Analysis

A separate adaptation analysis evaluated 140 candidate reasoning-step rewrites.

Only two candidates, or 1.43%, reduced student NLL. The remaining 138 did not.

The mean adapted-minus-original NLL difference was +0.5567, indicating that the rewrites had higher average NLL in this experiment.

**Reproducibility note:** The original candidate-level evaluation artifact for this separate 140-candidate experiment has not been recovered during the final repository review. The reported aggregate results are retained from the research documentation but could not be independently recalculated from the currently available files.

### V4 Adaptation Pilot

The V4 generator explored additional arithmetic-scaffolding rewrites.

Four new proposals were evaluated, and all four increased student step-level NLL.

These experiments showed that adding or restructuring mathematical explanations does not necessarily make the resulting reasoning easier for a smaller model to predict.

The early six-rewrite pilot, 140-candidate analysis, and V4 pilot were separate evaluations. Their results should not be combined without checking the candidates and scoring procedures.

## Training Experiments and Evaluation Results

### Historical 100-Question Validation Experiments

Earlier experiments used a 100-question validation subset to compare different training approaches.

| Experiment | Accuracy |
|---|---:|
| Original student | 47% |
| Full-CoT, 64 examples | 39% |
| Full-CoT, 256 examples | 36% |
| Full-CoT, 1,024 examples | 36% |
| Student-aware weighting, 1,024 examples | 35% |

The original-student and 64-example Full-CoT values were provisional and manually adjusted.

These early results were exploratory and should not be confused with the later corrected evaluations on the official 1,319-question GSM8K test set.

In the 1,024-example weighting experiment, the weighted model corrected six errors made by Full-CoT but regressed on seven other questions. This did not produce an improvement in aggregate validation accuracy.

### Full-CoT and Student-Aware Loss Weighting

I compared conventional Full-CoT fine-tuning with a student-aware training-loss weighting approach.

Both fine-tuned models used 1,024 training examples, 1,024 training updates, a learning rate of `5e-5`, and random seed 42.

The student-aware weighting experiment assigned a weight of 0.5 to target tokens in `ADAPT_CANDIDATE` reasoning steps. Other target tokens retained their normal weight.

The historical corrected official-test results were:

| Model | Correct Answers | Accuracy |
|---|---:|---:|
| Original Qwen student | 489/1,319 | 37.07% |
| Full-CoT LoRA | 405/1,319 | 30.71% |
| Student-aware loss weighting | 396/1,319 | 30.02% |

Neither fine-tuning method improved accuracy over the original student.

In a matched 100-question validation comparison, student-aware downweighting achieved 37% accuracy compared with 34% for Full-CoT.

That advantage did not carry over to the official test set.

On the test set, Full-CoT answered 65 questions correctly that student-aware weighting missed, while the weighted model uniquely answered 56 correctly. The difference was not statistically significant, with an exact McNemar p-value of 0.467207.

I also tested a final-step protection approach that restored normal loss weight to the final reasoning step in 162 training examples. It achieved 37% validation accuracy, matching the ordinary downweighting experiment without improving aggregate performance.

### Baseline Evaluation Differences

During the research, I found differences between saved evaluations of the original Qwen model.

The originally committed baseline recorded 493 correct answers out of 1,319. A separately preserved rerun recorded 489 correct answers.

The two evaluations used the same questions and reference answers but contained different generated responses.

The cause of this difference has not been established.

I also corrected an earlier answer-extraction procedure. The updated extraction prioritized:

1. An explicit `FINAL_ANSWER` value.
2. The last numerical LaTeX boxed answer.
3. The final numerical value as a fallback.

Offline rescoring corrected two original-student answers, for question IDs 623 and 1254, increasing that historical result from 487 to 489 correct answers.

Full-CoT and student-aware weighting scores were unchanged.

The 487-to-489 extraction correction is separate from the discrepancy between the saved 493-correct baseline and the later 489-correct rerun.

The KAR V2 evaluation also recorded a different paired baseline of 494 correct answers. That result belongs to the V2 evaluation series.

I have preserved these records separately rather than treating them as identical evaluations.

The corrected historical result is stored at:

`results/gsm8k_test1319_original_qwen_rescored.json`

For the question-level comparison and evaluation history, see [Baseline Evaluation Provenance](docs/baseline-evaluation-provenance.md).

## KAR V2: Approval-Gated Training and Evaluation

After the earlier experiments, I implemented a conservative KAR V2 pipeline that applies approved transformations to individual reasoning steps.

The experiment used 1,024 training examples containing 3,718 reasoning steps.

| Action | Count |
|---|---:|
| KEEP | 3,712 |
| ADAPT | 5 |
| REMOVE | 1 |

Six examples were changed, and 1,018 remained unchanged.

The transformed dataset was used for LoRA fine-tuning, and the saved adapter was evaluated on the official GSM8K test set.

### Recorded KAR V2 Results

| Model | Correct Answers | Accuracy |
|---|---:|---:|
| Paired original Qwen student | 494/1,319 | 37.45% |
| KAR V2 LoRA student | 384/1,319 | 29.11% |

The KAR V2 model performed 8.34 percentage points below its paired original-student baseline.

This result shows that the implemented workflow can produce transformed training data and a trained model, but it does not demonstrate improved reasoning accuracy.

Because only six training examples were changed, the experiment also does not isolate the effect of those modifications from the broader effects of fine-tuning.

The recorded results are preserved, and the saved adapter was successfully loaded during verification.

For implementation details and test instructions, see:

- [KAR Framework](docs/KAR_FRAMEWORK.md)
- [Professor Verification and Reproducibility](docs/PROFESSOR_REPRODUCIBILITY.md)


## V6B: Structured Retry Development Experiment

A separate V6B development experiment evaluated whether structured retry could improve mathematical reasoning accuracy.

On a 500-question development subset, structured retry answered 239 questions correctly (47.80%), compared with 228 correct answers (45.60%) for the V5 comparator.

This represents an improvement of 2.20 percentage points within that development experiment. However, these exploratory results do not establish an improvement on the official GSM8K test set.

V6B was an inference-time experiment and should not be confused with the KAR V2 training framework.


## V7: Verifier-Prioritized Independent Re-Solving

V7 investigated whether an arithmetic verifier could help select questions for another solving attempt.

The experiment used 1,000 project-held-out questions from the GSM8K training partition.

I compared the original Qwen model against verifier-prioritized re-solving and random re-solving.

Under numerical-equivalence scoring:

| Method | Correct Answers | Accuracy |
|---|---:|---:|
| Original Qwen | 520/1,000 | 52.00% |
| V7A — Verifier-Prioritized Retry | 493/1,000 | 49.30% |
| V7B — Random Retry | 474/1,000 | 47.40% |

V7A performed better than V7B, but both methods reduced accuracy relative to the original model.

The retry attempts were independent solutions rather than targeted repairs of the model's original reasoning.

An archive of 185 unique retry generations was preserved for later scoring and format analysis.

This experiment helped identify the risk of introducing regressions when asking a model to solve a problem again.

For the full protocol, original frozen scoring, numerical audit, and statistical results, see [V7 Experimental Results](docs/v7-experiment-results.md).

## V8: Conservative Arithmetic Correction

V8 explored a different approach after observing the regressions introduced by independent re-solving.

Instead of generating a new solution, V8 applies a deterministic correction rule to an existing model response.

The algorithm accepts a replacement only when specific arithmetic-consistency requirements are satisfied.

The recorded results were:

| Dataset | Original Accuracy | With V8 | Net Change |
|---|---:|---:|---:|
| Development (500) | 53.00% | 53.20% | +1 correct |
| V7 retrospective (1,000) | 52.00% | 52.20% | +2 correct |
| New V8 evaluation (1,000) | 51.30% | 51.50% | +2 correct |

The development and V7 comparisons were retrospective.

For the new V8 evaluation, the correction algorithm accepted seven candidates:

- Two incorrect answers were corrected.
- Five changed answers remained incorrect.
- No previously correct answers became incorrect.
- Final accuracy increased by 0.20 percentage points.

The exact McNemar p-value was 0.5000, so the observed improvement was not statistically significant.

The new evaluation questions were previously unused within this project's experimental subsets, but they came from GSM8K's official training partition. Possible exposure during Qwen's original pretraining cannot be excluded.

V8 is an inference-time output correction method. It does not update model weights or train a KEEP/ADAPT/REMOVE model.

For details, see [V8 Experimental Results](docs/v8-experiment-results.md).

## Reproducibility

I organized the repository to preserve the experimental settings, selected datasets, implementation scripts, and recorded results.

The prepared GSM8K subsets can be reconstructed using source-index manifests and the verified compatible dataset revision.

The main reproducibility files include:

- `configs/gsm8k_dataset_manifest_v2.json`
- `configs/gsm8k_v7_heldout1000_manifest_v1.json`
- `configs/gsm8k_v8_holdout1000_manifest_v1.json`
- `configs/v8_protocol_v1.json`
- `src/reconstruct_gsm8k_from_manifest.py`
- `src/build_kar_training_data_v2.py`
- `src/build_v7_dataset.py`
- `src/build_v8_holdout.py`
- `src/v8_arithmetic_guard_v1.py`
- `src/evaluate_v8_results.py`

The recorded Stevens Linux environment used Python 3.11, PyTorch 2.7.1 with CUDA 12.6, Transformers 4.52.4, and PEFT 0.15.2.

Some generated datasets and historical checkpoints remain local rather than being included in GitHub. The KAR V2 LoRA adapter, selected experimental outputs, and dataset reconstruction manifest are committed to the repository.

Previously generated experimental files should be preserved rather than overwritten during reproduction. The V8 results evaluator includes a safeguard against replacing an existing output artifact.

The KAR V2 dataset reconstruction, integration test, and saved-model inference checks were completed in the review environment. The archived full 1,319-question evaluation was not independently rerun there.

For detailed instructions, see [Professor Verification and Reproducibility](docs/PROFESSOR_REPRODUCIBILITY.md).

## Completed Work

The following research and experimental work has been completed:

- Literature review of reasoning distillation and student-capacity-aligned supervision.
- Design of the student-aware KEEP/ADAPT/REMOVE framework.
- GSM8K dataset preparation and source-index manifests.
- Original Qwen student baseline evaluation.
- Full-CoT LoRA fine-tuning with 1,024 training examples.
- Student-aware loss-weighting experiments.
- NLL analysis of 3,718 reasoning steps.
- Exploratory reasoning-step rewriting and adaptation experiments.
- Arithmetic consistency and equation-validation experiments.
- V6 structured inference retry investigations.
- V7 verifier-prioritized and random re-solving experiments.
- V8 conservative arithmetic correction and frozen evaluation.
- KAR V2 training-data construction and integration testing.
- Approval-gated KAR V2 LoRA training and GSM8K evaluation.
- Saved KAR V2 adapter verification.
- Research poster submission.
- Preparation of the final IEEE research paper.

### Implementation Status

| Component | Status |
|---|---|
| Original student evaluation | Implemented and evaluated |
| Full-CoT LoRA training | Implemented and evaluated |
| Student-aware loss weighting | Implemented and evaluated |
| Step-level NLL analysis | Implemented and tested |
| Candidate reasoning-step adaptation | Pilot evaluated |
| Arithmetic verification | Implemented and tested |
| Structured inference retries | Implemented and evaluated |
| V8 conservative arithmetic correction | Implemented and evaluated |
| Approval-gated KAR V2 pipeline | Implemented and evaluated |
| Fully automated dependency-aware KAR framework | Not validated |

The limited KAR V2 system is complete as an experimental implementation. Its evaluation does not establish improved accuracy or validate every component of the broader proposed framework.

## Research Documentation

The supporting documents provide details that are summarized in this README.

- [KAR Framework](docs/KAR_FRAMEWORK.md) — Proposed methodology, implemented safeguards, and KAR V2 results.
- [Professor Verification](docs/PROFESSOR_REPRODUCIBILITY.md) — Dataset reconstruction, integration testing, and saved-model evaluation instructions.
- [GSM8K Reproducibility](docs/gsm8k-reproducibility.md) — Dataset sources, manifests, formatting, and checksum verification.
- [Baseline Evaluation Provenance](docs/baseline-evaluation-provenance.md) — Differences between saved original-model evaluations.
- [V7 Experimental Results](docs/v7-experiment-results.md) — Independent re-solving methods, numerical scoring, and retry audits.
- [V8 Experimental Results](docs/v8-experiment-results.md) — Deterministic arithmetic correction and frozen evaluation.

## Research Papers Reviewed

### Foundational Research

[1] L. C. Magister, J. Mallinson, J. Adamek, E. Malmi, and A. Severyn, “Teaching Small Language Models to Reason,” Proceedings of ACL, 2023.

[2] L. H. Li, J. Hessel, Y. Yu, X. Ren, K.-W. Chang, and Y. Choi, “Symbolic Chain-of-Thought Distillation: Small Models Can Also ‘Think’ Step-by-Step,” Proceedings of ACL, 2023.

[3] X. Chen, S. Zhou, K. Liang, X. Sun, and X. Liu, “Skip-Thinking: Chunk-wise Chain-of-Thought Distillation Enable Smaller Language Models to Reason Better and Faster,” Proceedings of EMNLP, 2025.

### Recent Research

[4] X. Chen, Z. Sun, W. Guo, M. Zhang, Y. Chen, Y. Sun, H. Su, Y. Pan, D. Klakow, W. Li, and X. Shen, “Unveiling the Key Factors for Distilling Chain-of-Thought Reasoning,” Findings of the Association for Computational Linguistics: ACL 2025, pp. 15094–15119, 2025.

[5] X. Li, S. He, F. Lei, J. Yang, T. Su, K. Liu, and J. Zhao, “Teaching Small Language Models to Reason for Knowledge-Intensive Multi-Hop Question Answering,” Findings of the Association for Computational Linguistics: ACL 2024, pp. 7804–7816, 2024.

[6] Y. Li, X. Yue, Z. Xu, F. Jiang, L. Niu, B. Y. Lin, B. Ramasubramanian, and R. Poovendran, “Small Models Struggle to Learn from Strong Reasoners,” Findings of the Association for Computational Linguistics: ACL 2025, pp. 25366–25394, 2025.

[7] X. Chen, H. Huang, Y. Gao, Y. Wang, J. Zhao, and K. Ding, “Learning to Maximize Mutual Information for Chain-of-Thought Distillation,” Findings of the Association for Computational Linguistics: ACL 2024, pp. 6857–6868, 2024.

[8] X. Chen, S. Zhou, K. Liang, and X. Liu, “Distilling Reasoning Ability From Large Language Models With Adaptive Thinking,” IEEE Transactions on Neural Networks and Learning Systems, vol. 36, no. 11, pp. 19820–19833, 2025.

[9] G. Tang and F. Zhao, “SmartAD: Capacity-Aligned Agent Distillation for Small Language Models,” Findings of the Association for Computational Linguistics: ACL 2026, pp. 27045–27057, 2026.

### Benchmark and Dataset

[10] K. Cobbe et al., “Training Verifiers to Solve Math Word Problems,” arXiv preprint arXiv:2110.14168, 2021.

**Paper:** https://arxiv.org/abs/2110.14168

**Dataset:** https://huggingface.co/datasets/openai/gsm8k

## Research Limitations

The completed experiments focused on one small student model architecture and mathematical reasoning tasks from GSM8K.

The main limitations are:

- The training experiments used GSM8K reference reasoning rather than newly generated teacher-model traces.
- Student NLL estimates predictability, not mathematical correctness or reasoning necessity.
- Reasoning dependencies were assessed using heuristic checks.
- The implemented KAR V2 pipeline modified only six training examples.
- Adaptation and removal decisions required explicit approvals.
- The training experiments were not repeated across multiple random seeds.
- Historical baseline runs contained different generated responses, and the cause has not been fully established.
- V7 and V8 used project-held-out questions from GSM8K's training partition rather than its official test partition.
- Arithmetic verification detects only certain calculation inconsistencies.
- A corrected arithmetic equation does not guarantee a correct answer to the complete word problem.

The KAR V2 experiment did not improve held-out accuracy. V8 produced a small observed improvement, but that result was not statistically significant.

The completed results do not establish that the proposed framework is more accurate or efficient than existing reasoning-distillation methods.

## Project Status

**Course:** CPE 800, Stevens Institute of Technology

**Research implementation:** Completed historical experiments through V8, followed by the limited KAR V2 implementation, LoRA training, and evaluation.

**KAR V2:** The approval-gated workflow was implemented and tested. Its archived GSM8K evaluation recorded 29.11% accuracy compared with 37.45% for its paired original-student baseline.

**Research poster:** Presented and awarded second place.

**Final IEEE paper:** Completed eight-page manuscript; final submission pending.

**Submission deadline:** December 15, 2026.

## Future Work

The next stage of this research would focus on extending the limited KAR V2 implementation into a more automated student-aware reasoning-distillation system.

Important areas for further investigation include stronger reasoning-dependency checks, mathematical validation of proposed rewrites, and testing adaptations across a larger portion of the training dataset.

Controlled experiments with additional random seeds and more extensive comparisons would also be needed to determine whether step-level reasoning selection can improve model accuracy or training efficiency.

The current work provides an implemented starting point for those investigations while documenting the limitations observed in the completed experiments.
