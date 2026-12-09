# Forecasters

A forecaster reads a window of past values and predicts the next ones. DeepAR (Salinas et al. 2020) is a recurrent forecaster trained on the stream, and Chronos-2 a pretrained one. On the switching task, DeepAR learns the switches late and unevenly, and Chronos-2 stays at chance. On steep drift, Chronos-2 is near the Bayes risk from its first checkpoint, and DeepAR gets there slowly. Each reads one value per step, so they run only on the settings with one sample per step. [Settings](settings.md) defines them.

## Forecasters come near the Bayes risk on drift

```{include} figures/r4-risk.inc
```

On the switching task, DeepAR stays at chance through the first third of the run, then falls unevenly and ends above Pro-MLP. Chronos-2 trains on nothing and stays on the chance line. DeepAR (small) has about as many parameters as Pro-MLP (#250), and stays at chance through the whole run. [Size and cost](size-and-cost.md) shows what DeepAR spends.

On steep drift, Chronos-2 sits near the Bayes risk from its first checkpoint to the last. It reads all of a future's inputs together, and on drift those inputs fall on two lines, one on each side of the moving boundary. That may let it tell the classes apart from the inputs alone. These runs do not test that. DeepAR falls slowly and unevenly, and nears the Bayes risk by the end. DeepAR (small) and Pro-MLP (monomial) join this panel when their runs finish.

Each forecaster reads the labels as a series, with the input $x$ as a covariate. The label flips with $x$, so the series alone looks like noise. A forecaster has to read the label through $x$ and the phase of the task together. These runs do not show why DeepAR learns that slowly and Chronos-2 not at all.

**Reproduce.**

DeepAR and Chronos-2 run in worker environments of their own, which `uv` builds from `baselines/` on first use.

```{include} figures/forecasters-reproduce.inc
```
