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

## Planned Experimental Structure

Based on advisor feedback, the initial experiments will use:

- **Model Family:** Qwen2.5 or Qwen3
- **Student Model Range:** 0.5B–7B parameters
- **Initial Dataset:** GSM8K

The experimental structure is currently planned as:

1. Base Small Language Model
2. Standard Full Chain-of-Thought Distillation
3. Existing Relevant Distillation Method
4. Proposed Student-Aware Step-Level Method

The initial experiments will begin with a manageable student model before expanding to additional model sizes.

## Evaluation

Possible evaluation measurements include:

- Reasoning / answer accuracy
- Reasoning length
- Number of generated tokens
- Inference efficiency
- Training efficiency, where practical

Testing multiple student sizes may also help determine whether the usefulness of different reasoning supervision changes with student capability.

## Current Project Stage

**Current Stage: Literature Review + Baseline Experimental Development**

### Completed

- Reviewed foundational work on reasoning distillation
- Reviewed six recent papers related to CoT distillation and student capability
- Identified limitations in full-CoT reasoning transfer
- Identified student capability as an important factor in reasoning distillation
- Narrowed the research direction toward individual reasoning-step selection
- Received advisor feedback supporting the individual reasoning-step direction
- Selected Qwen2.5/Qwen3 as the initial model family
- Selected GSM8K as the initial reasoning dataset

### Current Work

- Preparing the Qwen + GSM8K experimental environment
- Implementing the Base SLM evaluation
- Preparing the standard Full-CoT distillation baseline
- Continuing focused literature review on step-level reasoning selection
- Developing the Mid-Stage research report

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

## Next Steps

1. Set up Qwen and GSM8K experimental environment.
2. Evaluate the base student model on GSM8K.
3. Implement the standard Full-CoT distillation baseline.
4. Continue reviewing closely related work on CoT pruning, compression, and step-level selection.
5. Refine the proposed student-aware step-level method.
6. Compare the proposed method against the baseline approaches.
7. Record and analyze experimental results.
8. Continue development of the Mid-Stage report.

## Project Status

**Research:** In Progress  
**Literature Review:** In Progress  
**Baseline Implementation:** Starting  
**Proposed Method:** Preliminary Design  
**Experiments:** Starting
