# Alternating binary labels

The input is constant, $x_t = 1$. The label is $y_t \sim \mathrm{Bernoulli}(0.2)$ at odd steps and $\mathrm{Bernoulli}(0.8)$ at even steps, drawn by {func}`prolearn.datasets.make_bernoulli` with `alternating=True`. This is Scenario 2 of Fig. 1 in De Silva et al. (NeurIPS 2024). The Bayes risk is 0.2, from predicting 0 at odd steps and 1 at even steps. A learner that ignores time can do no better than chance, 0.5.

**Learners.** An MLP ({class}`prolearn.nn.TorchMLPClassifier`, two hidden layers of 32 units, SGD with step size 0.1), with and without 50 harmonic time features, trained two ways:

- **Batch** ([the batch learner](../algorithms/batch.md)): at each checkpoint it trains from new weights on every sample so far, until the training loss stops falling or 100 epochs. Without time features this is Follow-the-Leader.
- **Online** ([the online learner](../algorithms/online.md)): at each step it takes one SGD step on its latest 8 samples. Without time features this is online SGD.

Both learning rates, 0.1 and 0.01, ran once on this setting and on [IID labels](bernoulli.md), to choose one for later settings. The figures below use 0.1, and the last figure shows 0.01. The first harmonic frequency, $\omega_1 = \pi$, gives $\cos \pi t = (-1)^t$, the step's parity.

**Evaluation.** 20 steps, evaluated at $t = 0$, before any data, and at steps 1, 2, 3, 4, 5, 7, 10, 14 and 20, spaced on a log scale. The batch arms refit at those steps only. Prospective risk uses uniform weights over $H = 200$ future steps and $K = 100$ futures per checkpoint, over 5 seeds. Each seed draws the same stream and futures for every arm. With 5 seeds, curves show the mean, and thin lines show each seed. See [evaluating a learner](../algorithms/evaluate.md).

![Prospective and instantaneous risk over time](figures/alternating-bernoulli-risk.svg)

At $t = 0$ every arm is at chance, 0.49 with time features and 0.50 without. Without time, both arms stay at 0.50. With time, the batch arm falls faster: 0.35 at step 5, 0.29 at step 10 and 0.23 at step 20, with seeds from 0.20 to 0.25. The online arm reaches 0.49, 0.41 and 0.25, with seeds from 0.20 to 0.30 at step 20. Neither has reached the Bayes risk of 0.2 in 20 steps. Instantaneous risk scores one sample per seed, so each seed's value is 0 or 1.

![Prospective risk against cumulative training FLOPs](figures/alternating-bernoulli-flops.svg)

Against computation the order reverses. By step 20 the online arm with time has spent 1.7 million training FLOPs, and the batch arm with time 110 million, about 65 times more, for 0.23 against 0.25.

![Per-seed difference in prospective risk, with time minus without](figures/alternating-bernoulli-paired.svg)

In all 5 seeds, for both batch and online, the arm with time features has the lower prospective risk at step 20.

![Prospective and instantaneous risk over time, learning rate 0.01](figures/alternating-bernoulli-risk-rate0.01.svg)

Both rates ran on the same seeds, streams and futures. At learning rate 0.01 the batch arms match their curves at 0.1, but the online arm with time barely learns in 20 steps: 0.48 at step 20, against 0.25 at 0.1. That gap chose 0.1 for later settings.
