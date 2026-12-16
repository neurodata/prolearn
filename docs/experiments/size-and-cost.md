# Low risk does not need the most compute

On the switching task with one sample per step, a Transformer reaches a late risk of 0 on every seed, with 450 billion training FLOPs. DeepAR (large) trains on about 2,700 times as many and stays above 0.1. Pro-MLP trains on about 300 times fewer than the Transformer, and its median late risk is 0.03. [Switching](../settings/switching.md) defines the task.

```{include} figures/r6-flops.inc
```

**Size.** Nor does low risk need a large model: the Transformer has 2,658 parameters, and DeepAR (large) has about 200,000. Size does not set the cost either. Pro-MLP and DeepAR both have about 2,800 parameters, and DeepAR trains on about 10,000 times the FLOPs.

**Limit.** The agents differ in more than compute, so the figure does not show that compute has no effect. Within DeepAR, the large version trains on about 80 times the FLOPs of the small one, and its late risk is lower. The figure counts training only, not prediction.

**Use it.** {doc}`../auto_examples/plot_size_and_cost` meters the training FLOPs of Pro-MLP on a short switching stream and reads its parameter count.

**Reproduce.**

```{include} figures/size-and-cost-reproduce.inc
```
