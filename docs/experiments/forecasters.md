# Forecasters

A forecaster reads a window of past values and predicts the next ones. DeepAR (Salinas et al. 2020) is a recurrent forecaster trained on the stream, and Chronos-2 a pretrained one. Neither reads time features, so neither is a [prospective learner](../algorithms/learner.md). Each reads one value per step, so they run only on [the switching task](periodic-sampling.md) with one sample per step, with 3 seeds.

![Prospective risk over time on the switching task with one sample per step, for the forecasters and the batch MLPs](figures/periodic-single-forecasters-risk.svg)

_**Figure 1.** DeepAR learns the switches, but more slowly than Pro-MLP. Chronos-2 does not._

![Prospective risk against cumulative training FLOPs on the switching task with one sample per step, for DeepAR and the batch MLPs](figures/periodic-single-forecasters-flops.svg)

_**Figure 2.** DeepAR's curve sits about six orders of magnitude right of Pro-MLP's._

DeepAR leaves chance later than Pro-MLP, falls unevenly and ends above it. Chronos-2 trains on nothing, so it is absent from Figure 2. By estimate, a prediction costs DeepAR about two orders of magnitude more than Pro-MLP, and Chronos-2 about four.

Each forecaster reads the labels as a series, with $x$ as a covariate. The label flips with $x$, so the series alone looks like noise. A forecaster has to read the label through $x$ and the phase of the task together. These runs do not show why DeepAR learns that slowly and Chronos-2 not at all.

## The MLPs and the trees

With one sample per step, the MLPs and the trees run as on [the switching task](periodic-sampling.md).

![Left: the label each task gives each input interval. Right: the active task at each step, above prospective risk over time, for the MLPs and trees that end significantly below chance](figures/periodic-single-risk.svg)

_**Figure 3.** As with Poisson samples, the learners that read time leave chance. The rest stay there ([risk](figures/periodic-single-risk-fails.svg), [FLOPs](figures/periodic-single-flops-fails.svg)). Their risk against training FLOPs is [here](figures/periodic-single-flops.svg)._

Pro-MLP drops near the Bayes risk in one checkpoint and stays there, apart from a late spike on one seed. Pro-OMLP falls gradually to meet it. Pro-Forest falls early but rebounds on one seed. Pro-OForest falls slowly and ends well above the MLPs.
