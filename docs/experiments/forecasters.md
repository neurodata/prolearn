# Forecasters

A forecaster reads a window of past values and predicts the next ones. DeepAR (Salinas et al. 2020) is a recurrent forecaster trained on the stream, and Chronos-2 a pretrained one. Neither reads time features, so neither is a [prospective learner](../algorithms/learner.md). Each reads one value per step, so they run only on [the switching task](periodic-sampling.md) with one sample per step, with 3 seeds.

![Prospective risk over time on the switching task with one sample per step, for the forecasters and the batch MLPs](figures/periodic-single-forecasters-risk.svg)

_**Figure 1.** DeepAR learns the switches, but more slowly than Pro-MLP. Chronos-2 does not._

![Prospective risk against cumulative training FLOPs on the switching task with one sample per step, for DeepAR and the batch MLPs](figures/periodic-single-forecasters-flops.svg)

_**Figure 2.** DeepAR spends about 800,000 times Pro-MLP's training FLOPs._

At step 500, DeepAR is at 0.07 and Pro-MLP at 0.01. Chronos-2 trains on nothing, so it is absent from Figure 2. A prediction costs about 5,400 FLOPs for Pro-MLP, 600,000 for DeepAR and 112 million for Chronos-2, by estimate for the forecasters.
