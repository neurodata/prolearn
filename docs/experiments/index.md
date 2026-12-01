# Experiments

Each page runs learners on one simulated setting and draws its figures from a committed result file, `docs/experiments/results/<setting>.json`. The scripts in `experiments/` write those files and draw the figures.

## A task that flips periodically

The input is one number, and the rule that maps it to a binary label flips every 10 steps. The number of samples at each step is drawn from a Poisson distribution with mean 1.

```{toctree}
:maxdepth: 1

periodic-sampling
```

**Learners.** The MLPs are multilayer perceptrons, {class}`prolearn.nn.TorchMLPClassifier`, with two hidden layers of 32 units, trained by SGD in batch and by AdaGrad online. The trees are gradient-boosted trees, {class}`prolearn.ensemble.HistGradientBoostingClassifier`, and an adaptive random forest, {class}`prolearn.benchmarks.ARFClassifier`, from River. The figures name them as follows:

| Name | Learner |
| --- | --- |
| MLP | Batch ([the batch learner](../algorithms/learner.md)). At each checkpoint it trains from new weights on every sample so far, and keeps those weights until the next checkpoint. Classical early stopping chooses how long it trains: it holds out a random 20% of steps, trains on the rest, and finds the epoch count with the least held-out loss. It then trains that many epochs from new weights on every sample. It reads $x$ alone |
| Pro-MLP | Prospective MLP: the MLP, also reading 50 harmonic time features, $\left(\sin \omega_{j} t, \cos \omega_{j} t\right)$ with $\omega_{j} = \pi / j$ for $j = 1, \ldots, 25$. It stops early by the latest data instead: it holds out the latest 20% of steps, chooses the epoch count with the least held-out loss, then refits on every sample for that many epochs |
| OMLP | Online ([the online learner](../algorithms/learner.md)). At each step with samples it updates on its latest 8 samples, with classical early stopping: it holds out 2 of them at random, searches up to 10 AdaGrad steps on the other 6, then takes the step count with the least held-out loss, possibly none, on all 8. AdaGrad steps at a constant rate of 0.1, scaled for each weight by the sum of its past squared gradients. It reads $x$ alone |
| Pro-OMLP | Prospective OMLP: the OMLP, also reading the same time features. It holds out its latest 2 samples instead of a random 2 |
| GBT | Batch, as the MLP. At each checkpoint it boosts new trees on the samples so far. Classical early stopping chooses the number of trees, up to 100: it holds out a random 20% of steps, boosts on the rest, and finds the tree count with the least held-out loss. It then boosts that many trees on every sample. Each leaf holds at least 20 samples. It reads $x$ alone |
| Pro-GBT | Prospective GBT: the GBT, also reading the same time features. It holds out the latest 20% of steps instead, then refits the chosen number of trees on every sample |
| ARF | Online, an adaptive random forest of 100 Hoeffding trees (Gomes et al. 2017). It learns each sample once, as it arrives. It replaces a tree whose errors drift. It reads $x$ alone |
| Pro-ARF | Prospective ARF: the ARF, also reading the same time features |

**Evaluation** ([evaluating a learner](../algorithms/evaluate.md)). Each run lasts 500 steps. It is evaluated every 50 steps from $t = 0$, 11 points spaced evenly on the linear time axis. The batch learners refit at those steps only. Each seed draws one stream of 700 steps, the same for every learner. The learner trains on its first 500 steps. A step may hold no samples or several. At each checkpoint $t$, prospective risk scores it on $K = 100$ continuations of $H = 200$ steps, with uniform weights over the steps. One is the stream's own steps $t + 1$ to $t + 200$, and the other 99 are drawn fresh from step $t$ on. The setting runs 3 seeds. Curves show the mean over seeds, and thin lines show each seed. The figures leave out instantaneous risk, since each step holds about one sample per seed, so its mean over 3 seeds is coarse, and a step with no samples has none. The result file keeps it.
