# Forecasters

A forecaster reads a window of past values and predicts the next ones. Two run here, as outside baselines. DeepAR (Salinas et al. 2020) is a recurrent forecaster, trained on the stream. Chronos-2 is pretrained and reads its context without training. Neither is a prospective learner: neither has time features, and neither follows [the prospective learner](../algorithms/learner.md). Each reads one value per step, so they run only on the switching task with one sample per step. That setting differs from [the Poisson switching task](periodic-sampling.md) only in the count of samples per step, and runs 3 seeds.

![Prospective risk over time on the switching task with one sample per step, for the forecasters and the batch MLPs](figures/periodic-single-forecasters-risk.svg)

_**Figure 1.** DeepAR leaves chance about when Pro-MLP does, falls more slowly, and ends above it. Chronos-2 stays at chance, with MLP. Prospective risk, the mean of 3 seeds in bold and each seed thin. Dotted: chance. Dashed: Bayes risk. Single seeds above 0.6 are cut off at the top._

![Prospective risk against cumulative training FLOPs on the switching task with one sample per step, for DeepAR and the batch MLPs](figures/periodic-single-forecasters-flops.svg)

_**Figure 2.** DeepAR spends about 800,000 times Pro-MLP's training FLOPs. Chronos-2 trains on nothing, so it has no place on this axis. Lines as in Figure 1._

DeepAR ends at 0.07 at step 500, against Pro-MLP's 0.01. Over the last quarter it averages 0.156, against Pro-MLP's 0.038. It trains with 1.2e15 FLOPs by step 500, against Pro-MLP's 1.5e9. A prediction costs it an estimated 600,000 FLOPs, against 5,400 for Pro-MLP.

Chronos-2 averages 0.496 over the last quarter. A prediction costs it an estimated 112 million FLOPs.
