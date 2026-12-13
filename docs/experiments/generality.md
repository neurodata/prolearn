# Generality

The table says where each family, with each time encoding, beats what a learner without time can reach. On the switching tasks that bar is chance, since each input is labeled both ways in equal measure. On drift it is the risk of a boundary fitted midway, since a learner without time can track where the classes are but not where they will be. [Settings](../settings/index.md) defines the tasks.

A learner beats the bar when its risk over the last quarter of the run sits below it. Each seed gives its mean over those checkpoints. The mean over seeds must be at least 0.05 below the bar, and a one-sided $t$ test over seeds must put it below the bar at level 0.05. Beating the bar is not reaching the Bayes risk. The result pages show how far each learner falls.

The switching column reads the task with Poisson samples, and the drift column the task with 20 samples per step. The forecasters read one value per step, so their cells read each task with one sample per step. They have no online arms. Qwen runs on both tasks, and Gemma and Astra only on switching.

Every family but the forecasters can read more than one sample per step.

| Family | More than one sample per step |
|---|---|
| MLPs | yes |
| Forests | yes |
| Transformers | yes |
| GRUs | yes |
| Forecasters | no |
| Language models | yes |

```{include} figures/generality.inc
```

No time encoding beats the bar on both kinds of task, in batch or online. Fourier features carry the switching task in every family that reads them, and fail on drift. Monomials carry the drift for the MLPs and the Transformers, and fail on switching. The forests fail on drift with either encoding, since a tree predicts a constant past the steps it has seen. RoPE-TF fails on drift, since its risk swings between checkpoints ([Prospective context learning](context-learning.md)). The GRU beats the bar only on drift, where its query offsets count the steps ahead, and OGRU does not. DeepAR beats the bar on both tasks, late, and DeepAR (small) does not on switching. Chronos-2 beats the bar on drift but not on switching.
