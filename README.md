# PhyQwen2.5-1.5B-Distill
Open-source repository for submission to WhiteCircle's Halo Competition.
> Kaggle Model: [Link](https://www.kaggle.com/models/anjelojannlaroza/phyqwen2.5-1.5b-distill)

# Model Summary

PhyQwen2.5-1.5B-Distill is post-trained causal language model based on Qwen2.5-1.5B from the Qwen2.5 family. 
<br>
<br>
The model architecture, as copied from the HuggingFace model card: Transformers with RoPE, SwiGLU, RMSNorm, Attention QKV bias and tied word embeddings. 
<br>
<br>
The model uses UGPhysics dataset, an undergraduate physics problem-set containing sentence-based problems wth text solutions in latex. 
<br>
<br>
It is trained to solve textbook problems on Physics and provide its solution and answer. It is not a conversational model therefore you must be direct with your problem description. 
<br>
<br>
Currently, it has a next-token prediction accuracy of 62% on the dataset but it is not yet evaluated fully.

# Version: v0.3

**LEGEND**

0 - Initial stages of training, smaller configurations, no sweeps yet, 1 dataset processed only under an SFT-LoRA trial run
<br>
.3 - No distillation yet from Qwen3.5-27B, lacking the script for reasoning trace pipeline, and further evaluations

## Methodology

<img width="1672" height="941" alt="image" src="https://github.com/user-attachments/assets/051c1547-6333-408b-8c45-73037fa11e15" />

## Results

Trained on **NVidia T4 x 2** with training runtime of **5 minutes and 28.67** seconds on **3** epochs across **315 steps**. The training also processed 7.63 samples (or ~0.96 steps) per second with a training loss of **1.54** and a mean token accuracy of **~61.9%**

# Model Characteristics

## Model initialization

Fine-tuned with SFTTrainer, peft, an LoRA from the HuggingFace API library.

## Model stats

Number of Parameters: 1.54B
Number of Paramaters (Non-Embedding): 1.31B
Number of Layers: 28
Number of Attention Heads (GQA): 12 for Q and 2 for KV
Context Length: Full 32,768 tokens

Source: https://huggingface.co/Qwen/Qwen2.5-1.5B

## Other details

The LoRA configuration is currently at:
Rank: 4
<br>
Alpha: 32
<br>
Dropout: 0.1

# Data Overview

| # | Column | Type |
| --- | --- | --- |
| 1 | `index` | `int64` |
| 2 | `domain` | `string · classes` |
| 3 | `subject` | `string · classes` |
| 4 | `topic` | `string · classes` |
| 5 | `problem` | `string · lengths` |
| 6 | `solution` | `string · lengths` |
| 7 | `answers` | `string · lengths` |
| 8 | `answer_type` | `string · classes` |
| 9 | `unit` | `string · classes` |
| 10 | `is_multiple_answer` | `bool` |
| 11 | `language` | `string · classes` |
| 12 | `level` | `string · classes` |

Source: https://huggingface.co/datasets/UGPhysics/ugphysics

## Training data

The following is the list of columns removed during pre-processing:
['index', 'problem', 'solution', 'answers', 'answer_type', 'unit', 'is_multiple_answer', 'language']

Wherein, the model was trained on:
['domain', 'subject', 'topic', 'problem', 'level']

The following is the list of subjects on the training data excluding Atomic Physics due to design choice.

| Subject | Rows |
| --- | --- |
| Classical Electromagnetism [EN] | 780 rows |
| Classical Mechanics [EN] | 1.67k rows |
| Electrodynamics [EN] | 368 rows |
| Geometrical Optics [EN] | 116 rows |
| Quantum Mechanics [EN] | 2.04k rows |
| Relativity [EN] | 414 rows |
| Semiconductor Physics [EN] | 372 rows |
| Solid-State Physics [EN] | 344 rows |
| Statistical Mechanics [EN] | 1.12k rows |
| Theoretical Mechanics [EN] | 638 rows |
| Thermodynamics [EN] | 744 rows |
| Wave Optics [EN] | 604 rows |

Source: https://huggingface.co/datasets/UGPhysics/ugphysics

>Full model card will be released soon
