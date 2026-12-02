# Small Language Model: Physics Knowledge Distillation
Open-source repository for submission to WhiteCircle's Halo Competition.

## About
It contains the training, evaluation, results, and other scripts needed to re-run the submission

The core question being asked: "Can a small language model generalize and reason over problem sets around physics by distilling
reasoning traces off of large language models?"

## Plan

The small language model is fine-tuned on human-written dataset covering: 
1. Units, Vectors, and Measurement
2. Kinematics and Dynamics (Mechanics)
3. Oscillations, Waves, and Fluids
4. Thermodynamics and Heat

Datasets:
1. Human-written Physics Dataset
2. Open-source Physics Dataset

Once fine-tuned, it will undergo evaluation and scored against correct-wrong answers with the human-written physics dataset and an open-source physics dataset. 
And keeping theweights from the initial fine-tuning, it will undergo knowledge distillation by feeding reasoning traces of a large language model, establishing
a Teacher-Student relationship. Afterwards, it is evaluated once again on the 2 datasets.

## Core Metrics

1. Kullback–Leibler (KL) Divergence
2. Mean Squared Error (MSE)
3. Knowledge Retention Score (KRS)
4. Output Agreement
