# A flipping task with a random number of samples per step

The task is the one on [the periodic page](periodic.md), but its label rule flips every 10 steps instead of 20. The number of samples at each step is drawn from a Poisson distribution with mean 1. The setting passes `samples_per_step=scipy.stats.poisson(1)` to {func}`prolearn.datasets.make_periodic`. About a third of the steps then have no sample, and some have up to 6. The continuations that score each checkpoint are drawn the same way. This is the Poisson setting of Fig. 2 in Bai et al. (AGI 2025, arXiv 2507.07965). The Bayes risk is 0, and chance is 0.5.

Each run lasts 500 steps. It is evaluated every 50 steps from $t = 0$, giving 11 points. The rest of the evaluation is as on [the Experiments index](index.md).

![Left: the label each task gives each input interval. Right: the active task at each step, above prospective risk over time](figures/periodic-poisson-risk.svg)

Task A labels $x \in [1, 2]$ as 1 and $x \in [-2, -1]$ as 0. Task B flips both labels. The strip above the risk panel marks the active task: A for steps 1 to 10, B for steps 11 to 20, and so on.

MLP, OMLP and GBT stay between 0.49 and 0.51. Pro-MLP falls between steps 150 and 250, at a step that differs by seed. Its 3 seeds are at 0.03, 0.09 and 0.10 at step 250. It is at 0.00 on all 3 seeds at step 500. Pro-OMLP starts falling before Pro-MLP, at 0.37, 0.39 and 0.33 at step 100, but falls more slowly. Its 3 seeds are at 0.02, 0.06 and 0.05 at step 500.

Pro-GBT falls first. Its 3 seeds are at 0.10, 0.04 and 0.38 at step 100, and at 0.06, 0.05 and 0.12 at step 150. From step 250 they stay between 0.02 and 0.05. They end at 0.03, 0.04 and 0.03 at step 500, above Pro-MLP's 0.00.

![Prospective risk against cumulative training FLOPs](figures/periodic-poisson-flops.svg)

By step 500, Pro-MLP has spent 1.2 to 3.1 billion training FLOPs across seeds, and Pro-OMLP 691 to 769 million, including the search of up to 10 AdaGrad steps before each update. Pro-GBT has spent 2.0 to 2.3 billion. The trees' FLOPs are estimated from their node counts, and the MLPs' are measured.
