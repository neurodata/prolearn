# IID binary labels

The input is constant, $x_t = 1$, and the label is $y_t \sim \mathrm{Bernoulli}(0.2)$ at every step, drawn by {func}`prolearn.datasets.make_bernoulli`. This is Scenario 1 of Fig. 1 in De Silva et al. (NeurIPS 2024). The future looks like the past, so time cannot help. The Bayes risk is 0.2, from always predicting 0. Chance is 0.5, a uniform guess over the two labels.

**Learners.** An online MLP ({class}`prolearn.nn.TorchMLPClassifier`, two hidden layers of 32 units, step size 0.1, buffer of 8 samples), with and without 50 harmonic time features. See [the online learner](../algorithms/online.md).

**Evaluation.** 20 steps, evaluated at every step and at $t = 0$, before any data, with uniform weights over $H = 200$ future steps and $K = 100$ futures per checkpoint, over 5 seeds. Each seed draws the same stream and futures for both arms. With 5 seeds, curves show the mean, and thin lines show each seed. See [evaluating a learner](../algorithms/evaluate.md).

![Prospective and instantaneous risk over time](figures/bernoulli-risk.svg)

Before any data, at $t = 0$, each untrained learner predicts mostly one label, so each seed's risk is near 0.2 or 0.8. Their mean is 0.43 with time features and 0.44 without, near chance, 0.5, as expected from 5 seeds. After one sample, 4 of 5 seeds drew label 0 and learned to predict it, so the mean is 0.32, the expected risk after one sample. By step 6 every seed sits at the Bayes risk. At step 20 the mean is 0.20 for both. Each estimate averages 20,000 future samples, so its standard error is about 0.003. Instantaneous risk scores one sample per seed, so each seed's value is 0 or 1.

![Per-seed difference in prospective risk, with time minus without](figures/bernoulli-paired.svg)

The difference stays at zero, as it should when time carries no information.
