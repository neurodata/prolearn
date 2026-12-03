# Forecasters

A forecaster reads a window of past values and predicts the next ones. DeepAR (Salinas et al. 2020) is a recurrent forecaster trained on the stream, and Chronos-2 a pretrained one. Neither reads time features, so neither is a [prospective learner](../algorithms/learner.md). Each reads one value per step, so they run only on [the switching task](periodic-sampling.md) with one sample per step, with 3 seeds.

![Prospective risk over time on the switching task with one sample per step, for the forecasters and the batch MLPs](figures/periodic-single-forecasters-risk.svg)

_**Figure 1.** DeepAR learns the switches, but more slowly than Pro-MLP. Chronos-2 does not._

![Prospective risk against cumulative training FLOPs on the switching task with one sample per step, for DeepAR and the batch MLPs](figures/periodic-single-forecasters-flops.svg)

_**Figure 2.** DeepAR's curve sits about six orders of magnitude right of Pro-MLP's._

DeepAR leaves chance later than Pro-MLP, falls unevenly and ends above it. Chronos-2 trains on nothing, so it is absent from Figure 2. By estimate, a prediction costs DeepAR about two orders of magnitude more than Pro-MLP, and Chronos-2 about four.
