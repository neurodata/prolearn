# Online prospective learning

An MLP that updates on each step's samples, and never trains again on the whole past, falls below chance when it reads time. Without time it stays at chance. [Switching](../settings/switching.md) defines the task.

```{include} figures/r5-online.inc
```

**Use it.** {doc}`../auto_examples/plot_online_learning` trains Pro-OMLP (monomial) and OMLP one step at a time on a short drifting stream.

**Reproduce.**

```{include} figures/online-learning-reproduce.inc
```
