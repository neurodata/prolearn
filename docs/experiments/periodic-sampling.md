# A flipping task with a random number of samples per step

The input is $x \sim \mathcal{U}([-2, -1] \cup [1, 2])$. The label is $y = \mathbf{1}\lbrace x > 0 \rbrace$ in the first block of 10 steps and its opposite in the next, alternating every 10 steps, drawn by {func}`prolearn.datasets.make_periodic`. The number of samples at each step is drawn from a Poisson distribution with mean 1. The setting passes `samples_per_step=scipy.stats.poisson(1)` to {func}`prolearn.datasets.make_periodic`. About a third of the steps then have no sample, and some have up to 6. The continuations that score each checkpoint are drawn the same way. This is the Poisson setting of Fig. 2 in Bai et al. (AGI 2025, arXiv 2507.07965). The Bayes risk is 0, from the sign of $x$ and the block's parity, and chance is 0.5. The time features include $\omega_{10} = \pi / 10$, whose period of 20 steps is that of the label rule.

A learner that ignores time has prospective risk 0.5, chance. Its prediction is the same at every future step, and the window of $H = 200$ future steps spans 10 full cycles: half its steps follow each rule.

The evaluation is as on [the Experiments index](index.md).

![Left: the label each task gives each input interval. Right: the active task at each step, above prospective risk over time](figures/periodic-poisson-risk.svg)

Task A labels $x \in [1, 2]$ as 1 and $x \in [-2, -1]$ as 0. Task B flips both labels. The strip above the risk panel marks the active task: A for steps 1 to 10, B for steps 11 to 20, and so on.

MLP, OMLP and GBT stay between 0.49 and 0.51. Pro-MLP falls between steps 150 and 250, at a step that differs by seed. Its 3 seeds are at 0.03, 0.09 and 0.10 at step 250. It is at 0.00 on all 3 seeds at step 500. Pro-OMLP starts falling before Pro-MLP, at 0.37, 0.39 and 0.33 at step 100, but falls more slowly. Its 3 seeds are at 0.02, 0.06 and 0.05 at step 500.

Pro-GBT falls first. Its 3 seeds are at 0.10, 0.04 and 0.38 at step 100, and at 0.06, 0.05 and 0.12 at step 150. From step 250 they stay between 0.02 and 0.05. They end at 0.03, 0.04 and 0.03 at step 500, above Pro-MLP's 0.00.

ARF stays between 0.49 and 0.52. Pro-ARF falls slowly and has not converged by step 500. Its 3 seeds are at 0.42, 0.43 and 0.43 at step 200, and at 0.30, 0.28 and 0.13 at step 500, the highest final risks of the arms with time features.

![Prospective risk against cumulative training FLOPs](figures/periodic-poisson-flops.svg)

By step 500, Pro-MLP has spent 1.2 to 3.1 billion training FLOPs across seeds, and Pro-OMLP 691 to 769 million, including the search of up to 10 AdaGrad steps before each update. Pro-GBT has spent 2.0 to 2.3 billion. The trees' FLOPs are estimated from their node counts, and the MLPs' are measured. ARF and Pro-ARF are absent from this figure, since their training FLOPs are not counted.
