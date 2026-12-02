# The simplest switching task

Two tasks take turns. Each sees the same inputs, one number from one of two separate intervals. Task A labels the upper interval 1 and the lower interval 0, and task B flips both labels. The task switches every 10 steps, so the active rule depends on the time. {func}`prolearn.datasets.make_periodic` draws the stream and defines it exactly. Each step holds a Poisson number of samples, with mean 1. This is the Poisson setting of Fig. 2 in Bai et al. (AGI 2025, arXiv 2507.07965).

**Evaluation.** Each run lasts 500 steps and is scored every 50 steps from step 0. At each checkpoint, prospective risk averages $K = 100$ futures of $H = 200$ steps, with uniform weights over the steps. Each seed draws one stream of 700 steps, shared by every learner. The setting runs 3 seeds. The learners are those of [the Algorithms index](../algorithms/index.md).

![Left: the label each task gives each input interval. Right: the active task at each step, above prospective risk over time, for the arms that end significantly below chance](figures/periodic-poisson-risk.svg)

_**Figure 1.** Learners that read the time leave chance, and all but Pro-OForest end within 0.1 of the Bayes risk by step 500. Left: the label each task gives each input interval. Top right: the active task at each step. Bottom right: prospective risk, the mean of 3 seeds in bold and each seed thin. Pro- arms read harmonic time features, RoPE- arms read the step through rotary attention, and O marks an online learner. Dotted: chance. Dashed: Bayes risk. Single seeds above 0.6 are cut off at the top._

The batch learners stay at chance for a while, then fall steeply: Pro-Forest first, then Pro-MLP, then Pro-TF. Their online counterparts start falling sooner but descend more gradually. Pro-OForest is the slowest and still well above the others at step 500. The rotary Transformers leave chance earliest but bounce before they settle.

![Left: the label each task gives each input interval. Right: the active task at each step, above prospective risk over time, for the arms that do not end significantly below chance](figures/periodic-poisson-risk-fails.svg)

_**Figure 2.** Learners that ignore time stay at chance. GRU and OGRU read the order of their samples but not the step. Panels and lines as in Figure 1. Their risk against training FLOPs is [here](figures/periodic-poisson-flops-fails.svg)._

The arms without time, MLP, OMLP, Forest, OForest, TF and OTF, stay between 0.49 and 0.51. GRU and OGRU stay between 0.47 and 0.52.

![Prospective risk against cumulative training FLOPs, for the arms that end significantly below chance](figures/periodic-poisson-flops.svg)

_**Figure 3.** The learners that leave chance span nearly five orders of magnitude of training FLOPs. Prospective risk against cumulative training FLOPs, for the arms of Figure 1. Lines as in Figure 1._

Pro-Forest reaches low risk with the fewest training FLOPs, and the batch Transformers, Pro-TF and RoPE-TF, spend about a thousand times more to reach similar risk.

DeepAR (Salinas et al. 2020), a recurrent forecaster, runs only with one sample per step, and on that variant it ends at 0.07 against Pro-MLP's 0.01, with 800,000 times the training FLOPs ([risk](figures/periodic-single-risk.svg), [FLOPs](figures/periodic-single-flops.svg)).
