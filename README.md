# CPE-800-SLM-Reasoning-Distillation

Research project investigating knowledge distillation methods for improving reasoning capabilities in Small Language Models (SLMs).

## Project Overview

This repository contains the research and experimental work for my CPE 800 research project at Stevens Institute of Technology.

The project investigates how Knowledge Distillation (KD) can be used to improve the reasoning capabilities of Small Language Models (SLMs). Large Language Models (LLMs) have demonstrated strong reasoning capabilities, but their computational requirements can make them difficult to use in environments with limited resources. Smaller language models require fewer resources, but they may lose some of these reasoning capabilities.

The goal of this project is to study recent approaches for transferring reasoning knowledge from larger teacher models to smaller student models and identify limitations in current Chain-of-Thought (CoT) distillation methods.

## Current Research Question

The research is currently focused on the following question:

**Can reasoning information be selected or adapted at the individual reasoning-step level based on the capability of the student model, rather than distilling the teacher's complete reasoning chain?**

This research question developed from the literature review, which showed that stronger, longer, or more detailed teacher reasoning does not always provide better supervision for smaller language models.

## Literature Review Findings

The literature review has focused on recent work involving:

- Chain-of-Thought knowledge distillation
- Reasoning granularity
- Reasoning decomposition
- Small-model learnability
- Reasoning information selection
- Adaptive reasoning
- Student-capacity-aligned distillation

### Main Findings

Several important patterns have emerged from the literature:

1. More detailed Chain-of-Thought reasoning does not always improve smaller student models.
2. The capability of the student model affects what reasoning it can successfully learn.
3. Restructuring or decomposing teacher reasoning can improve reasoning transfer.
4. Stronger teacher models do not automatically produce better student models.
5. Adaptive reasoning strategies can help match reasoning supervision to the problem or student.
6. Recent capacity-aligned approaches show that student capability can be used when selecting teacher reasoning trajectories.

The main pattern identified so far is:

**The strongest or most detailed teacher reasoning is not automatically the best supervision for a small language model.**

## Current Research Direction

The current direction is to investigate **student-aware step-level reasoning distillation**.

Existing approaches have explored adapting reasoning length, structure, thinking strategies, and complete teacher trajectories. The current research investigates whether the reasoning transfer process can instead operate at the level of individual reasoning steps.

For example:

Teacher Reasoning:

Step 1 → Step 2 → Step 3 → Step 4 → Step 5

Instead of automatically distilling the complete reasoning chain, the proposed direction investigates whether individual reasoning steps can be evaluated and selected or adapted according to the learning capability of the student model.

The goal is to preserve useful reasoning while reducing reasoning supervision that may be unnecessary or difficult for a smaller student model to learn.

This is currently a preliminary research direction and will continue to be evaluated against related work on CoT compression, pruning, and reasoning-step selection.

## Experimental Implementation and Results

### Experimental Setup

- Student model: Qwen/Qwen2.5-0.5B-Instruct
- Dataset: GSM8K
- Training examples: 1,024
- Held-out validation examples: 100
- Training method: LoRA fine-tuning
- Reasoning supervision: GSM8K reference solutions

The current experiments use GSM8K reference reasoning.
A separate teacher model was not used to generate these
training chains.

### Earlier 100-Question Validation Results

| Experiment | Accuracy |
|---|---:|
| Original student | 47% (provisional, manually adjusted) |
| Full-CoT, 64 examples | 39% (provisional, manually adjusted) |
| Full-CoT, 256 examples | 36% |
| Full-CoT, 1,024 examples | 36% |
| Student-aware weighting, 1,024 examples | 35% |

All results refer to the same 100-question validation set.

The 1,024-example weighted model corrected six errors
made by the Full-CoT model but regressed on seven other
questions. No improvement in aggregate answer accuracy
has yet been demonstrated.

### Step-Level Student Analysis

Using the original student model:

- 1,024 training questions were analyzed.
- 3,718 reasoning steps received NLL scores.
- 2,599 steps were classified KEEP.
- 828 steps were classified ADAPT_CANDIDATE.
- 291 steps were classified KEEP_REVIEW.

Dependency relationships are heuristic candidates,
not fully verified logical dependencies.

### Adaptation Pilot

Six conservative rewriting proposals were evaluated.

All six produced lower step-level NLL than their
original versions, with an average change of
approximately -0.640.

The generator covered only 6 of 828 adaptation
candidates (0.72%). Some proposals still require
semantic review.

These NLL reductions do not demonstrate improved
downstream accuracy.

### Method Status

The proposed framework uses KEEP, ADAPT, and REMOVE
decisions based on student difficulty and reasoning
dependencies.

The completed weighted-LoRA experiment is an ablation,
not the full KEEP/ADAPT/REMOVE implementation.

Automatic removal has not been validated, and no
complete adapted model has yet demonstrated improved
held-out accuracy.

### Official GSM8K Held-Out Evaluation

The final comparison used 1,319 questions from the
official GSM8K test split, with no overlap against
the prepared training or validation questions.

All models used the same evaluation prompt, greedy
decoding, and a maximum of 512 generated tokens.

| Model | Correct | Accuracy |
|---|---:|---:|
| Original Qwen student | 489/1,319 | 37.07% |
| Full-CoT LoRA (5e-5) | 405/1,319 | 30.71% |
| Student-aware downweighting (5e-5) | 396/1,319 | 30.02% |

The two fine-tuned models used 1,024 training examples,
1,024 training updates, and random seed 42.

Student-aware downweighting assigned weight 0.5 to
tokens in ADAPT_CANDIDATE reasoning steps, while other
target tokens retained their normal weight.

On the 100-question validation set, student-aware
downweighting achieved 37% versus 34% for matched
Full-CoT training. This advantage did not generalize
to the official held-out test set.

On the test set, Full-CoT answered 65 questions correctly
that student-aware downweighting missed, while the
student-aware model uniquely answered 56 correctly.
The difference was not statistically significant
(exact McNemar p = 0.467207).

An additional final-step protection ablation restored
normal weight to the final reasoning step in 162 training
examples. It achieved 37% validation accuracy, matching
ordinary downweighting without improving aggregate
validation performance.

### Answer-Extraction Correction

The original scoring procedure prioritized the
FINAL_ANSWER tag and otherwise used the final numerical
value appearing in the response.

The corrected procedure prioritizes:

1. An explicit FINAL_ANSWER value.
2. The last numeric LaTeX boxed answer.
3. The final numerical value as a fallback.

Offline rescoring corrected two original-student answers
(question IDs 623 and 1254). Original Qwen accuracy
increased from 487/1,319 to 489/1,319.

Full-CoT and student-aware scores were unchanged.

The original outputs remain preserved. The corrected
baseline is stored in:

`results/gsm8k_test1319_original_qwen_rescored.json`

### V4 Adaptation Findings

The V4 generator introduced additional arithmetic
scaffolding rewrites. Four new proposals were evaluated,
and all four increased student step-level NLL.

These findings indicate that mathematically valid
rewrites do not necessarily provide easier supervision.

### Experimental Limitations

The completed training experiments are student-aware
token-weighting ablations, not an end-to-end implementation
of the proposed KEEP/ADAPT/REMOVE framework.

The models use GSM8K reference reasoning rather than
new reasoning generated by a separate teacher model.

Step dependencies remain heuristic, and experiments
were not repeated across multiple random seeds.

The tested student-aware method did not outperform
conventional Full-CoT or the original student on the
official held-out test set.

These negative findings are retained as part of the
research rather than presented as improvements.

### Reproducibility

Primary implementation files are maintained in src/.
Selected experimental outputs are maintained in results/.

Processed datasets and model checkpoints are excluded
from Git because they are generated or stored locally.

The Stevens Linux environment uses Python 3.11,
PyTorch 2.7.1 with CUDA 12.6, Transformers 4.52.4,
and PEFT 0.15.2.

## Research Papers Reviewed

### Foundational / Initial Research

[1] L. C. Magister, J. Mallinson, J. Adamek, E. Malmi, and A. Severyn,
“Teaching Small Language Models to Reason,” Proceedings of ACL, 2023.

[2] L. H. Li, J. Hessel, Y. Yu, X. Ren, K.-W. Chang, and Y. Choi,
“Symbolic Chain-of-Thought Distillation: Small Models Can Also ‘Think’ Step-by-Step,”
Proceedings of ACL, 2023.

[3] X. Li, S. He, F. Lei, J. Yang, T. Su, K. Liu, and J. Zhao,
“Teaching Small Language Models to Reason for Knowledge-Intensive Multi-Hop Question Answering,”
Findings of ACL, 2024.

[4] X. Chen, S. Zhou, K. Liang, X. Sun, and X. Liu,
“Skip-Thinking: Chunk-wise Chain-of-Thought Distillation Enable Smaller Language Models to Reason Better and Faster,”
Proceedings of EMNLP, 2025.

### Recent Research Review

[5] X. Chen, Z. Sun, W. Guo, M. Zhang, Y. Chen, Y. Sun, H. Su, Y. Pan,
D. Klakow, W. Li, and X. Shen,
“Unveiling the Key Factors for Distilling Chain-of-Thought Reasoning,”
Findings of the Association for Computational Linguistics: ACL 2025,
pp. 15094–15119, 2025.

[6] X. Li, S. He, F. Lei, J. Yang, T. Su, K. Liu, and J. Zhao,
“Teaching Small Language Models to Reason for Knowledge-Intensive Multi-Hop Question Answering,”
Findings of the Association for Computational Linguistics: ACL 2024,
pp. 7804–7816, 2024.

[7] Y. Li, X. Yue, Z. Xu, F. Jiang, L. Niu, B. Y. Lin,
B. Ramasubramanian, and R. Poovendran,
“Small Models Struggle to Learn from Strong Reasoners,”
Findings of the Association for Computational Linguistics: ACL 2025,
pp. 25366–25394, 2025.

[8] X. Chen, H. Huang, Y. Gao, Y. Wang, J. Zhao, and K. Ding,
“Learning to Maximize Mutual Information for Chain-of-Thought Distillation,”
Findings of the Association for Computational Linguistics: ACL 2024,
pp. 6857–6868, 2024.

[9] X. Chen, S. Zhou, K. Liang, and X. Liu,
“Distilling Reasoning Ability From Large Language Models With Adaptive Thinking,”
IEEE Transactions on Neural Networks and Learning Systems,
vol. 36, no. 11, pp. 19820–19833, 2025.

[10] G. Tang and F. Zhao,
“SmartAD: Capacity-Aligned Agent Distillation for Small Language Models,”
Findings of the Association for Computational Linguistics: ACL 2026,
pp. 27045–27057, 2026.

### Benchmark and Dataset References

[11] K. Cobbe et al., "Training Verifiers to Solve Math Word Problems," arXiv preprint arXiv:2110.14168, 2021.

**Paper:** https://arxiv.org/abs/2110.14168

**Dataset:** https://huggingface.co/datasets/openai/gsm8k


## Next Steps

1. Verify and expand dependency-safe reasoning adaptations.
2. Preserve the verified evaluation and scoring audit.
3. Evaluate the complete student-aware method against
   the existing baselines.
4. Improve source-code organization and reproducibility.
5. Finalize the research poster for November 27, 2026.
6. Continue the IEEE-format final research paper.

## Project Status

**Research:** In progress

**Full-CoT baseline:** Completed through 1,024 examples

**Student-aware weighting ablation:** Completed

**Step-level NLL analysis:** Completed

**Keep/Adapt/Remove implementation:** In development

**Poster target:** November 27, 2026
