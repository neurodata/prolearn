# Some forecasters can prospectively learn on some tasks

DeepAR and Chronos-2 read past labels as a series and forecast the next ones. On drift, Chronos-2 reaches the Bayes risk before a prospective MLP does, and without training. On switching, Chronos-2 stays at chance. DeepAR, at about Pro-MLP's size, stays at chance too. DeepAR (large) falls below chance, later than the MLP. [Switching](../settings/switching.md) and [Drift](../settings/steep-drift.md) define the tasks, here with one sample per step.

```{include} figures/r4-risk.inc
```

**Limits.** A forecaster reads one value per step, so it cannot run on the streams with several samples per step.

**Reproduce.**

```{include} figures/forecasters-reproduce.inc
```
