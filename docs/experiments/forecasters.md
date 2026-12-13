# Chronos-2 tracks drift but not switching

DeepAR and Chronos-2 read past labels as a series and forecast the next ones. On drift, Chronos-2 reaches the Bayes risk before a prospective MLP does, and without training. On switching, neither forecaster leaves chance, while the MLP does. DeepAR here is about Pro-MLP's size. [Switching](../settings/switching.md) and [Drift](../settings/steep-drift.md) define the tasks, here with one sample per step.

```{include} figures/r4-risk.inc
```

**Limits.** A forecaster reads one value per step, so it cannot run on the streams with several samples per step.

**Reproduce.**

```{include} figures/forecasters-reproduce.inc
```
