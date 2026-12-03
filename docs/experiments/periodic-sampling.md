# The simplest switching task

Two tasks take turns. Each sees the same inputs, one number from one of two separate intervals. Task A labels the upper interval 1 and the lower interval 0, and task B flips both labels. The task switches every 10 steps, so the active rule depends on the time. {func}`prolearn.datasets.make_periodic` draws the stream and defines it exactly. Each step holds a Poisson number of samples, with mean 1. This is the Poisson setting of Fig. 2 in Bai et al. (AGI 2025, arXiv 2507.07965).

**Evaluation.** Each run lasts 500 steps and is scored every 50 steps from step 0. At each checkpoint, prospective risk averages $K = 100$ futures of $H = 200$ steps, with uniform weights over the steps. Each seed draws one stream of 700 steps, shared by every learner. The setting runs 3 seeds. The learners are the MLPs and the trees of [the Algorithms index](../algorithms/index.md). The Transformers and GRUs ran on this setting too, and [the context learners' page](context-learners.md) reports them.

![Left: the label each task gives each input interval. Right: the active task at each step, above prospective risk over time, for the arms that end significantly below chance](figures/periodic-poisson-risk.svg)

_**Figure 1.** Learners that read the time leave chance, and all but Pro-OForest end within 0.1 of the Bayes risk by step 500. Left: the label each task gives each input interval. Top right: the active task at each step. Bottom right: prospective risk, the mean of 3 seeds in bold and each seed thin. Pro- arms read harmonic time features, and O marks an online learner. Dotted: chance. Dashed: Bayes risk. Single seeds above 0.6 are cut off at the top._

The batch learners stay at chance for a while, then fall steeply: Pro-Forest first, then Pro-MLP. Their online counterparts start falling sooner but descend more gradually. Pro-OForest is the slowest and still well above the others at step 500.

![Left: the label each task gives each input interval. Right: the active task at each step, above prospective risk over time, for the arms that do not end significantly below chance](figures/periodic-poisson-risk-fails.svg)

_**Figure 2.** Learners that ignore time stay at chance. Panels and lines as in Figure 1. Their risk against training FLOPs is [here](figures/periodic-poisson-flops-fails.svg)._

The arms without time, MLP, OMLP, Forest and OForest, stay between 0.49 and 0.51.

![Prospective risk against cumulative training FLOPs, for the arms that end significantly below chance](figures/periodic-poisson-flops.svg)

_**Figure 3.** The learners that leave chance end within about one and a half orders of magnitude of training FLOPs, from 8e7 for Pro-OForest to 2e9 for Pro-Forest. Prospective risk against cumulative training FLOPs, for the arms of Figure 1. Lines as in Figure 1._

Pro-Forest reaches low risk with the fewest training FLOPs. The forecasters DeepAR and Chronos-2 run only with one sample per step, and [their page](forecasters.md) reports them.
