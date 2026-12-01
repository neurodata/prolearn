# Experiments

Each page runs learners on one simulated setting and draws its figures from a committed result file, `docs/experiments/results/<setting>.json`. The scripts in `experiments/` write those files and draw the figures.

## A task that flips periodically

The input is one number, and the rule that maps it to a binary label flips every 20 steps.

```{toctree}
:maxdepth: 1

periodic
periodic-sampling
```

The second page runs the task for 500 steps with a period of 10 and a Poisson(1) number of samples per step.

**Learners.** The MLPs are multilayer perceptrons, {class}`prolearn.nn.TorchMLPClassifier`, with two hidden layers of 32 units, trained by SGD in batch and by AdaGrad online. The trees are gradient-boosted trees, {class}`prolearn.ensemble.HistGradientBoostingClassifier`, and an adaptive random forest, {class}`prolearn.benchmarks.ARFClassifier`, from River. The forest runs on the 20-step task only. The Transformers, {class}`prolearn.nn.TorchTransformerClassifier` ([the Transformer learner](../algorithms/transformer.md)), also run on the 20-step task only. Each has 2 layers of width 64 with 4 heads, and trains with nanochat's optimizers and learning rates. The figures name them as follows:

| Name | Learner |
| --- | --- |
| MLP | Batch ([the batch learner](../algorithms/learner.md)). At each checkpoint it trains from new weights on every sample so far, and keeps those weights until the next checkpoint. Classical early stopping, as in scikit-learn, chooses how long it trains: it holds out a random 20% of steps, trains on the rest, and keeps the weights of the epoch with the least held-out loss. It reads $x$ alone |
| Pro-MLP | Prospective MLP: the MLP, also reading 50 harmonic time features, $\left(\sin \omega_{j} t, \cos \omega_{j} t\right)$ with $\omega_{j} = \pi / j$ for $j = 1, \ldots, 25$. It stops early by the latest data instead: it holds out the latest 20% of steps, chooses the epoch count with the least held-out loss, then refits on every sample for that many epochs |
| OMLP | Online ([the online learner](../algorithms/learner.md)). At each step it updates on its latest 8 samples, with classical early stopping: it holds out 2 of them at random, searches up to 10 AdaGrad steps on the other 6, then takes the step count with the least held-out loss, possibly none, on all 8. AdaGrad steps at a constant rate of 0.1, scaled for each weight by the sum of its past squared gradients. It reads $x$ alone |
| Pro-OMLP | Prospective OMLP: the OMLP, also reading the same time features. It holds out its latest 2 samples instead of a random 2 |
| GBT | Batch, as the MLP. At each checkpoint it boosts new trees on the samples so far. Classical early stopping chooses the number of trees, up to 100: it holds out a random 20% of steps, boosts on the rest, and keeps the tree count with the least held-out loss. Each leaf holds at least 20 samples. It reads $x$ alone |
| Pro-GBT | Prospective GBT: the GBT, also reading the same time features. It holds out the latest 20% of steps instead, then refits the chosen number of trees on every sample |
| ARF | Online, an adaptive random forest of 100 Hoeffding trees (Gomes et al. 2017). It learns each sample once, as it arrives, and replaces a tree whose errors drift. It reads $x$ alone |
| Pro-ARF | Prospective ARF: the ARF, also reading the same time features |
| TF | Batch, as the MLP. Each token holds one sample's $x$ and label, and a query token hides its label. At each checkpoint it trains from new weights on contexts of 64 samples, each paired with later samples up to 200 steps ahead. Prospective early stopping chooses the epoch count, as for Pro-MLP, though TF reads no time. It predicts from its latest 64 samples. Its attention sees only the order of the tokens |
| Pro-TF | Prospective TF: the TF, with the same time features as Pro-MLP added to each token. Its attention still sees only the order of the tokens |
| RoPE-TF | The TF, with rotary attention on each sample's step, so a query sees its offset to every context sample |
| OTF | Online, the same Transformer. At each step it takes one gradient step on its latest 64 samples as queries. Each query's context ends at an offset drawn from the evaluation's weights |
| Pro-OTF | Prospective OTF: the OTF, with time features on each token as for Pro-TF |
| RoPE-OTF | The OTF, with rotary attention on steps as for RoPE-TF |

**Evaluation** ([evaluating a learner](../algorithms/evaluate.md)). Each run lasts 1200 steps. It is evaluated every 50 steps from $t = 0$, 25 points spaced evenly on the linear time axis. The batch learners refit at those steps only. Each seed draws one stream of 1400 steps, the same for every learner. The learner trains on its first 1200 steps. At each checkpoint $t$, prospective risk scores it on $K = 100$ continuations of $H = 200$ steps, with uniform weights over the steps. One is the stream's own steps $t + 1$ to $t + 200$, and the other 99 are drawn fresh from step $t$ on. The setting runs 3 seeds. Curves show the mean over seeds, and thin lines show each seed. The figures leave out instantaneous risk, since at 3 seeds each step's mean takes only the values 0, 1/3, 2/3 and 1. The result file keeps it.
