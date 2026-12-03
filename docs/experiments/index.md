# Experiments

Each setting page runs the MLPs and the trees on one simulated setting, and each learner page runs one kind of learner across settings. The figures draw from the committed runs in `runs/<setting>/`, one folder per arm and seed, keeping the arms that `runs/<setting>/status.toml` marks shown. The docs build draws them. The scripts in `experiments/` run the arms and draw the figures.

## The simplest switching task

Two tasks take turns every 10 steps, and each labels the same inputs the opposite way. Each step holds a Poisson number of samples, with mean 1.

```{toctree}
:maxdepth: 1

periodic-sampling
```

## Infinitely many tasks

The boundary between two classes moves 0.4 per step, the whole gap between them over the horizon. Batch MLPs read polynomial time features of $t$, against learners without time and with harmonic features.

```{toctree}
:maxdepth: 1

linear-drift-steep
```

## Learners

The context learners, the Transformers and the GRUs, beside the MLPs on all three settings, with a section on their size and context. The forecasters, Chronos-2 and DeepAR, beside the MLPs and the trees on the periodic task with one sample per step.

```{toctree}
:maxdepth: 1

context-learners
forecasters
```

**Learners.** [The Algorithms index](../algorithms/index.md) names and describes every learner the pages run. Each page states its own evaluation settings.

**Prospective risk.** At each checkpoint, the learner stops and predicts the future. Prospective risk is the share of its predictions that are wrong over the next $H$ steps, averaged over $K$ futures that continue the stream from that checkpoint. A learner that guesses scores chance, 0.5, and one that knows the rule at every step scores the Bayes risk, 0 here. [Evaluating a learner](../algorithms/evaluate.md) gives the algorithm, and {func}`prolearn.model_selection.evaluate_over_time` computes it.

**Reading the figures.** Bold curves show the mean over seeds, and thin lines show each seed. Each setting page and the forecasters page draw two figures of risk. The first holds the arms that beat chance over the last quarter of the run. Each seed gives its mean risk over the checkpoints in that quarter. The mean over seeds must be at least 0.05 below chance, and a one-sided $t$-test over seeds must put it below chance at level 0.05. The second holds the rest. The margin keeps out arms at chance whose seeds agree closely, such as at 0.497 and 0.498. The context learners page splits its figures by mode instead, batch and online. Risk above chance is worse than a coin, so the risk axes stop at 0.6, and single seeds above it are cut off at the top. The figures leave out instantaneous risk, which the result files keep.
