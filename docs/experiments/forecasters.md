# Forecasters fall short of a prospective MLP

DeepAR and Chronos-2 read past labels as a series and forecast the next ones. On the switching task, neither matches an MLP that reads time. DeepAR here is about Pro-MLP's size. [Switching](../settings/switching.md) defines the task with one sample per step.

```{include} figures/r4-risk.inc
```

**Limits.** A forecaster reads one value per step, so it cannot run on the streams with several samples per step. On drift, Chronos-2 sits near the Bayes risk from its first checkpoint.

**Reproduce.**

```{include} figures/forecasters-reproduce.inc
```
