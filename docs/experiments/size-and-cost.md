# Low risk does not need a large model

On the switching task with one sample per step, a Transformer with 2,658 parameters reaches a late risk of 0 on every seed. DeepAR (large), with about 200,000, stays above 0.1 and trains on about 2,700 times the FLOPs. [Switching](../settings/switching.md) defines the task.

```{include} figures/r6-flops.inc
```

**Limit.** The learners differ in more than size, so the figure shows that a small model can reach low risk, not that size alone sets it. Nor does it hold for each class: DeepAR stays near chance at about Pro-MLP's size, and DeepAR (large) falls below it.

**Use it.** {doc}`../auto_examples/plot_size_and_cost` meters the training FLOPs of Pro-MLP on a short switching stream and reads its parameter count.

**Reproduce.**

```{include} figures/size-and-cost-reproduce.inc
```
