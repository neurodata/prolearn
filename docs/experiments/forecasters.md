# Forecasters fall short of a prospective MLP

DeepAR and Chronos-2 read past labels as a series and forecast the next ones. On the switching task, neither matches an MLP that reads time. [Settings](settings.md) defines the task with one sample per step.

```{include} figures/r4-risk.inc
```

**Limits.** A forecaster reads one value per step, so it cannot run on the streams with several samples per step. On steep drift, Chronos-2 sits near the Bayes risk from its first checkpoint.

**Reproduce.**

```{include} figures/forecasters-reproduce.inc
```
