# Prospective learning works, no time fails

An MLP that reads time approaches the Bayes risk on a task that switches every 10 steps, and the same MLP without time stays at chance. [Switching](../settings/switching.md) defines the task, and [Evals](../settings/evals.md) defines prospective risk.

```{include} figures/r1-risk.inc
```

Pro-MLP starts at chance, falls steeply, and levels off near the Bayes risk. MLP sees each input labeled both ways equally often, so it stays on the chance line.

**Use it.** {doc}`The example <../auto_examples/plot_prospective_learning>` trains Pro-MLP and MLP on a short switching stream and draws their prospective risk.

**Reproduce.**

```{include} figures/prospective-learning-reproduce.inc
```
