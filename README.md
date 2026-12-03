# Small Language Model: Physics Knowledge Distillation
Open-source repository for submission to WhiteCircle's Halo Competition.

## About
It contains the training, evaluation, results, and other scripts needed to re-run the submission

The core question being asked: "Can a small language model generalize and reason over the different problem types around physics by distilling
reasoning traces off of large language models?"

## Plan
The small language model is trained with SFT (Supervised Fine-Tuning)

Student Model: Qwen2.5=1.5B
<br>
Teacher Model: Qwen3.8-27B

Once fine-tuned, it will undergo evaluation and scored against correct-wrong answers with the physics dataset. And keeping the weights from the initial fine-tuning, it will undergo knowledge distillation by feeding reasoning traces of a large language model, establishing
a Teacher-Student relationship. Afterwards, it is evaluated once again on the dataset.

## Dataset
[Physics Dataset](https://huggingface.co/datasets/UGPhysics/ugphysics?collection=true)

## Problem types:
1. Laws Application
2. Knowledge Recall
3. Math Derivation
4. Practical Application

## Pipeline

**INITIAL FINE-TUNING:**

``Qwen2.5 1.5B`` **->** ``UG Physics Dataset``
<br>
``Fine-tuned with SFTTrainer HF class, AdamW Optimizer``
<br>
``Split dataset into train-test``
<br>
``Perform Q&A on dataset's problem column``
<br>
``Score each answer (0, 1)``
<br>

**KNOWLEDGE DISTILLATION:**
<br>

``Take the fine-tuned Qwen2.5 1.5B`` **->**  ``Qwen3.8-27B Teacher Model``
<br>
``Teacher model receives a randomized Q&A`` **->** ``teacher logits output -> Qwen2.5-1.5B``
<br>
``Student model answers a randomized Q&A`` **->** ``correct & wrong -> Teacher model attempts to answer``
<br>
``Teacher logits output from the attempt`` **->** ``KL Divergence with Student logits output``
<br>

## Core Metrics

1. Correct & Wrong Rate
2. Kullback–Leibler (KL) Divergence
