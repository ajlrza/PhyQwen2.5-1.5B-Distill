## About

It contains the training, evaluation, results, and other scripts needed to re-run the model post-training

> **The core question being asked:** Can a small language model generalize and reason over the different problem types around physics by distilling reasoning traces off of large language models?

## Plan

The small language model is trained with SFT (Supervised Fine-Tuning)

* **Student Model:** Qwen2.5=1.5B
* **Teacher Model:** Qwen3.8-27B

Once fine-tuned, it will undergo evaluation and scored against correct-wrong answers with the physics dataset. And keeping the weights from the initial fine-tuning, it will undergo knowledge distillation by feeding reasoning traces of a large language model, establishing a Teacher-Student relationship. Afterwards, it is evaluated once again on the dataset.

## Dataset

[Physics Dataset](https://huggingface.co)

### Problem types:

1. Laws Application
2. Knowledge Recall
3. Math Derivation
4. Practical Application

## Methodology

<img width="1672" height="941" alt="image" src="https://github.com/user-attachments/assets/051c1547-6333-408b-8c45-73037fa11e15" />

### INITIAL FINE-TUNING:

* `Qwen2.5 1.5B` **→** `UG Physics Dataset`
* Fine-tuned with SFTTrainer HF class, AdamW Optimizer
* Split dataset into train-test
* Perform Q&A on dataset s problem column
* Score each answer (0, 1)

### KNOWLEDGE DISTILLATION:

* Take the fine-tuned `Qwen2.5 1.5B` **→** `Qwen3.8-27B` Teacher Model
* Teacher model receives a randomized Q&A **→** teacher logits output **→** `Qwen2.5-1.5B`
* Student model answers a randomized Q&A **→** correct & wrong **→** Teacher model attempts to answer
* Teacher logits output from the attempt **→** KL Divergence with Student logits output

## Core Metrics

1. **Correct & Wrong Rate**
   * `Correct Rate = (1 / N) ∑ᵢ sᵢ` , where `sᵢ ∈ {0, 1}`
   * `Wrong Rate = 1 − Correct Rate = (1 / N) ∑ᵢ (1 − sᵢ)`

2. **Kullback–Leibler (KL) Divergence**
   * `D_KL(P_teacher ∥ Q_student) = ∑ₓ P_teacher(x) · log( P_teacher(x) / Q_student(x) )`
   * `L_KD = T² · D_KL( softmax(z_T / T) ∥ softmax(z_S / T) )`
