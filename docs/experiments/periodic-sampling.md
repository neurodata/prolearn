# A flipping task with a random number of samples per step

The input is $x \sim \mathcal{U}([-2, -1] \cup [1, 2])$. The label is $y = \mathbf{1}\lbrace x > 0 \rbrace$ in the first block of 10 steps and its opposite in the next, alternating every 10 steps, drawn by {func}`prolearn.datasets.make_periodic`. The number of samples at each step is drawn from a Poisson distribution with mean 1. The setting passes `samples_per_step=scipy.stats.poisson(1)` to {func}`prolearn.datasets.make_periodic`. About a third of the steps then have no sample, and some have up to 6. The continuations that score each checkpoint are drawn the same way. This is the Poisson setting of Fig. 2 in Bai et al. (AGI 2025, arXiv 2507.07965). The Bayes risk is 0, from the sign of $x$ and the block's parity, and chance is 0.5. The time features include $\omega_{10} = \pi / 10$, whose period of 20 steps is that of the label rule.

A learner that ignores time has prospective risk 0.5, chance. Its prediction is the same at every future step, and the window of $H = 200$ future steps spans 10 full cycles: half its steps follow each rule.

The evaluation is as on [the Experiments index](index.md).

![Left: the label each task gives each input interval. Right: the active task at each step, above prospective risk over time, for the arms with time features or rotary steps](figures/periodic-poisson-risk.svg)

Task A labels $x \in [1, 2]$ as 1 and $x \in [-2, -1]$ as 0. Task B flips both labels. The strip above the risk panel marks the active task: A for steps 1 to 10, B for steps 11 to 20, and so on.

The arms without time, MLP, OMLP, Forest, OForest, TF and OTF, stay between 0.49 and 0.51. GRU and OGRU read the order of their context and each query's offset from its latest sample, but no step. Their means over seeds stay between 0.47 and 0.52, and their seeds between 0.46 and 0.53, so they stay at chance too. The arms without time have their own figures, of [risk over time](figures/periodic-poisson-risk-no-time.svg) and of [risk against training FLOPs](figures/periodic-poisson-flops-no-time.svg), not shown here.

Pro-MLP falls between steps 150 and 250, at a step that differs by seed. Its 3 seeds are at 0.04, 0.12 and 0.09 at step 250, and at 0.01, 0.07 and 0.02 at step 500. Pro-OMLP starts falling before Pro-MLP, at 0.39, 0.40 and 0.32 at step 100, but falls more slowly. Its 3 seeds are at 0.01, 0.07 and 0.08 at step 500.

Pro-Forest falls first. Its 3 seeds are at 0.10, 0.04 and 0.38 at step 100, and at 0.06, 0.05 and 0.12 at step 150. From step 250 they stay between 0.02 and 0.05. They end at 0.03, 0.04 and 0.03 at step 500, against Pro-MLP's 0.01, 0.07 and 0.02.

Pro-OForest falls slowly, and not steadily on each seed. Its 3 seeds are at 0.39, 0.43 and 0.46 at step 200, and at 0.29, 0.20 and 0.10 at step 500, the highest final risks of the arms with time features.

![Prospective risk against cumulative training FLOPs, for the arms with time features or rotary steps](figures/periodic-poisson-flops.svg)

By step 500, Pro-MLP has spent 0.84 to 1.4 billion training FLOPs across seeds, and Pro-OMLP 463 to 509 million, including the search of up to 10 AdaGrad steps before each update. Pro-Forest has spent 2.0 to 2.3 billion, and Pro-OForest 80 to 84 million, the fewest of these arms. The MLPs' FLOPs are measured. The trees' are estimated: Pro-Forest's from its node counts, and Pro-OForest's from River's source and each tree's node snapshot, as {doc}`its Algorithms page <../algorithms/arf-flops>` gives.
