# Experiments

Each page runs learners on one simulated setting and draws its figures from a committed result file, `docs/experiments/results/<setting>.json`. The scripts in `experiments/` write those files and draw the figures.

## Binary label streams

The input is constant, $x_{t} = 1$, and the label is binary. The settings differ in how the label's distribution changes over time.

```{toctree}
:maxdepth: 1

bernoulli
alternating-bernoulli
```

**Learners.** Each is a multilayer perceptron, {class}`prolearn.nn.TorchMLPClassifier`, with two hidden layers of 32 units, trained by SGD. The figures name them as follows:

| Name | Learner |
| --- | --- |
| MLP | Batch ([the batch learner](../algorithms/batch.md)). At each checkpoint it trains from new weights on every sample so far, and keeps those weights until the next checkpoint. Prospective early stopping chooses how long it trains: the epoch count that gives the least prospective risk on the latest 20% of steps. It reads $x$ alone |
| Pro-MLP | Prospective MLP: the MLP, also reading 50 harmonic time features, $\left(\sin \omega_{j} t, \cos \omega_{j} t\right)$ with $\omega_{j} = \pi / j$ for $j = 1, \ldots, 25$ |
| OMLP | Online ([the online learner](../algorithms/online.md)). At each step it takes one SGD step on its latest 8 samples. The step size starts at 0.3 and shrinks with the samples seen, but never below 0.01. It reads $x$ alone |
| Pro-OMLP | Prospective OMLP: the OMLP, also reading the same time features |

**Evaluation** ([evaluating a learner](../algorithms/evaluate.md)). Each run lasts 200 steps. It is evaluated at $t = 0$, before any data, and at steps 1, 2, 3, 6, 11, 19, 34, 62, 111 and 200, spaced on a log scale. The batch learners refit at those steps only. Prospective risk uses uniform weights over $H = 200$ future steps and $K = 100$ futures per checkpoint. Each setting runs 100 seeds, and each seed draws the same stream and futures for every learner. Curves show the mean over seeds, and bands show the mean's 95% interval. Instantaneous risk scores the one sample at each step, so each seed's value is 0 or 1.

## A task that flips periodically

The input is one number, and the rule that maps it to a binary label flips every 20 steps.

```{toctree}
:maxdepth: 1

periodic
```

**Learners.** The four learners above, with the same settings.

**Evaluation.** Each run lasts 1200 steps. It is evaluated every 50 steps from $t = 0$, 25 points spaced evenly on the linear time axis. The batch learners refit at those steps only. Prospective risk uses uniform weights over $H = 200$ future steps and $K = 100$ futures per checkpoint. The setting runs 3 seeds, and each seed draws the same stream and futures for every learner. Curves show the mean over seeds, and thin lines show each seed. The figures leave out instantaneous risk, since at 3 seeds each step's mean takes only the values 0, 1/3, 2/3 and 1. The result file keeps it.
