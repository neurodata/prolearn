# Forecasters

A forecaster reads a window of past values and predicts the next ones. DeepAR (Salinas et al. 2020) is a recurrent forecaster trained on the stream, and Chronos-2 a pretrained one. On the switching task, DeepAR learns the switches late, unevenly and at far higher cost than Pro-MLP, and Chronos-2 stays at chance. Each reads one value per step, so they run only on the settings with one sample per step. [Settings](settings.md) defines them.

```{include} figures/r4-risk.inc
```

```{include} figures/r4-flops.inc
```

DeepAR stays at chance through the first third of the run, then falls unevenly and ends above Pro-MLP. Against training FLOPs, its curve sits far to the right of Pro-MLP's, past the right end of every other learner's. Chronos-2 trains on nothing and stays on the chance line. DeepAR (small) has about as many parameters as Pro-MLP (#250), and stays at chance through the whole run, though its training FLOPs pass Pro-MLP's.

Each forecaster reads the labels as a series, with the input $x$ as a covariate. The label flips with $x$, so the series alone looks like noise. A forecaster has to read the label through $x$ and the phase of the task together. These runs do not show why DeepAR learns that slowly and Chronos-2 not at all.

The drift half of this page waits on the runs of `linear-drift-steep-single` (#233), which give the forecasters a drifting stream with one sample per step.

## Reproduce

DeepAR and Chronos-2 run in worker environments of their own, which `experiments/run.py` sets up.

```{include} figures/forecasters-reproduce.inc
```
