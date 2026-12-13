# Prospective learning works, no time fails

A learner that reads time approaches the Bayes risk on a task whose rule switches with time. The same learner without time stays at chance. The figure shows it for an MLP. [Settings](../settings/index.md) defines the switching task and {ref}`the eval <evals>`, prospective risk.

```{include} figures/r1-risk.inc
```

Pro-MLP starts at chance, falls steeply, and levels off near the Bayes risk. MLP sees each input labeled both ways equally often, so it stays on the chance line.

**Use it.** {doc}`The example <../auto_examples/plot_prospective_learning>` trains Pro-MLP and MLP on a short switching stream and draws their prospective risk.

**Reproduce.**

```{include} figures/prospective-learning-reproduce.inc
```
