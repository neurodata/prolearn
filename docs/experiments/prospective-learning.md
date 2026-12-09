# Prospective learning works, no time fails

A learner that reads time approaches the Bayes risk on a task whose rule switches with time. The same learner without time stays at chance. The figure shows it for an MLP. [Settings](settings.md) defines the switching task and {ref}`the eval <evals>`, prospective risk.

```{include} figures/r1-risk.inc
```

**Use it.** {doc}`The forest example <../auto_examples/plot_prospective_learning>` runs the same contrast with forests. It trains Pro-Forest and Forest on a short switching stream and draws their prospective risk.

**Reproduce.**

```{include} figures/prospective-learning-reproduce.inc
```
