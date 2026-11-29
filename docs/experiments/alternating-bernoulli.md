# Alternating binary labels

The input is constant, $x_t = 1$. The label is $y_t \sim \mathrm{Bernoulli}(0.2)$ at odd steps and $\mathrm{Bernoulli}(0.8)$ at even steps, drawn by {func}`prolearn.datasets.make_bernoulli` with `alternating=True`. This is Scenario 2 of Fig. 1 in De Silva et al. (NeurIPS 2024). The Bayes risk is 0.2, from predicting 0 at odd steps and 1 at even steps. A learner that ignores time can do no better than chance, 0.5.

**Learners.** An online MLP ({class}`prolearn.nn.TorchMLPClassifier`, two hidden layers of 32 units, step size 0.1, buffer of 8 samples), with and without 50 harmonic time features. The first harmonic frequency, $\omega_1 = \pi$, gives $\cos \pi t = (-1)^t$, the step's parity. See [the online learner](../algorithms/online.md).

**Evaluation.** 20 steps, evaluated at every step and at $t = 0$, before any data, with uniform weights over $H = 200$ future steps and $K = 100$ futures per checkpoint, over 5 seeds. Each seed draws the same stream and futures for both arms. With 5 seeds, curves show the mean, and thin lines show each seed. See [evaluating a learner](../algorithms/evaluate.md).

![Prospective and instantaneous risk over time](figures/alternating-bernoulli-risk.svg)

At $t = 0$ both arms are at chance, 0.49 with time features and 0.50 without. Without time, the mean prospective risk stays at 0.50. With time, it falls to 0.41 at step 10 and 0.25 at step 20, with seeds from 0.20 to 0.30. It has not reached the Bayes risk of 0.2 in 20 steps. Instantaneous risk scores one sample per seed, so each seed's value is 0 or 1.

![Per-seed difference in prospective risk, with time minus without](figures/alternating-bernoulli-paired.svg)

In all 5 seeds, the arm with time features has the lower prospective risk at step 20.
