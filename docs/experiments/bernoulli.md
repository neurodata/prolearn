# IID binary labels

The input is constant, $x_t = 1$, and the label is $y_t \sim \mathrm{Bernoulli}(0.2)$ at every step, drawn by {func}`prolearn.datasets.make_bernoulli`. This is Scenario 1 of Fig. 1 in De Silva et al. (NeurIPS 2024). The future looks like the past, so time cannot help. The Bayes risk is 0.2, from always predicting 0. Chance is 0.5, a uniform guess over the two labels.

**Learners.** An MLP ({class}`prolearn.nn.TorchMLPClassifier`, two hidden layers of 32 units, SGD with step size 0.1), with and without 50 harmonic time features, trained two ways:

- **Batch** ([the batch learner](../algorithms/batch.md)): at each checkpoint it trains from new weights on every sample so far, until the training loss stops falling or 100 epochs. Without time features this is Follow-the-Leader.
- **Online** ([the online learner](../algorithms/online.md)): at each step it takes one SGD step on its latest 8 samples. Without time features this is online SGD.

Both learning rates, 0.1 and 0.01, ran once on this setting and on [alternating labels](alternating-bernoulli.md), to choose one for later settings. The figures below use 0.1, and the last figure shows 0.01.

**Evaluation.** 20 steps, evaluated at $t = 0$, before any data, and at steps 1, 2, 3, 4, 5, 7, 10, 14 and 20, spaced on a log scale. The batch arms refit at those steps only. Prospective risk uses uniform weights over $H = 200$ future steps and $K = 100$ futures per checkpoint, over 5 seeds. Each seed draws the same stream and futures for every arm. With 5 seeds, curves show the mean, and thin lines show each seed. See [evaluating a learner](../algorithms/evaluate.md).

![Prospective and instantaneous risk over time](figures/bernoulli-risk.svg)

Before any data, at $t = 0$, each untrained learner predicts mostly one label, so each seed's risk is near 0.2 or 0.8. Their mean is 0.43 with time features and 0.44 without, near chance, 0.5, as expected from 5 seeds. After one sample, 4 of 5 seeds drew label 0 and learned to predict it, so the mean is 0.32, the expected risk after one sample.

Three arms reach the Bayes risk by step 10 and stay there: both online arms and the batch arm without time. The batch arm with time does not. Its mean is 0.43 at step 10 and 0.37 at step 20, with seeds from 0.32 to 0.44. Each refit trains to a plateau on few samples, with 50 time features, so it can fit noise in the labels to the steps where they fell, and the steps ahead inherit that noise. The curves fit that account, but this experiment does not separate it from effects of optimization or initialization. Each risk estimate averages 20,000 future samples, so its standard error is about 0.003. Instantaneous risk scores one sample per seed, so each seed's value is 0 or 1.

![Prospective risk against cumulative training FLOPs](figures/bernoulli-flops.svg)

By step 20 the batch arms, refitting at 9 steps, have spent 10 to 40 million training FLOPs. The online arms, updating at every step, have spent 0.9 to 1.7 million.

![Per-seed difference in prospective risk, with time minus without](figures/bernoulli-paired.svg)

For the online arms the difference stays at zero, as it should when time carries no information. For the batch arms, time features raise prospective risk at step 20 in every seed.

![Prospective and instantaneous risk over time, learning rate 0.01](figures/bernoulli-risk-rate0.01.svg)

At learning rate 0.01 the online arms reach the Bayes risk later, by step 10, and the batch arm with time overfits less: 0.23 at step 20, with seeds from 0.20 to 0.31. Its fits run 47 to 100 epochs, against 19 to 72 at 0.1.
