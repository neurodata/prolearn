# Forests can also prospectively learn

Gradient-boosted trees that read Fourier features of time approach the Bayes risk on the switching task. Without time they stay at chance. So prospective learning does not depend on neural networks. [Switching](../settings/switching.md) defines the task.

```{include} figures/r7-trees.inc
```

**Limit.** A tree predicts a constant past the steps it has seen, so no encoding lets it extend a drift.

**Reproduce.**

```{include} figures/trees-reproduce.inc
```
