# A flipping task with a random number of samples per step

The task is the one on [the periodic page](periodic.md), with the label rule flipping every 10 steps instead of 20. It runs twice. In `periodic-p10` each step has one sample. In `periodic-poisson` the number of samples at each step is drawn from a Poisson distribution with mean 1, through `samples_per_step=scipy.stats.poisson(1)` in {func}`prolearn.datasets.make_periodic`. About a third of the steps then have no sample, and some have up to 6. The continuations that score each checkpoint are drawn the same way. This is the comparison of Fig. 2 in Bai et al. (AGI 2025, arXiv 2507.07965). The Bayes risk is 0 under both rules, and chance is 0.5.

Each run lasts 500 steps. It is evaluated every 50 steps from $t = 0$, giving 11 points. The rest of the evaluation is as on [the Experiments index](index.md).

![Prospective risk over time, with one sample per step on the left and a Poisson(1) number of samples per step on the right](figures/periodic-sampling-risk.svg)

MLP and OMLP stay at 0.50 under both rules. Pro-MLP falls between steps 200 and 300 under both. With one sample per step, its 3 seeds are at 0.07, 0.05 and 0.01 by step 300. With Poisson sampling they are at 0.01, 0.07 and 0.09. It is at 0.00 on all 3 seeds at step 500 under both rules. Pro-OMLP falls more slowly. With one sample per step, its 3 seeds are at 0.13, 0.34 and 0.19 at step 500. With Poisson sampling, they are at 0.11, 0.18 and 0.20.

![Prospective risk against cumulative training FLOPs, with Poisson sampling](figures/periodic-poisson-flops.svg)

With Poisson sampling, by step 500 Pro-MLP has spent 1.2 to 3.1 billion training FLOPs across seeds, and Pro-OMLP 52 million.

Under both sampling rules, the learners with time reach low prospective risk and the learners without time stay at chance. The three seeds show similar prospective risks under the two rules. With three seeds, this comparison is descriptive.
