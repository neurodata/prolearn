# Low risk does not need the most compute

On the switching task with one sample per step, a Transformer reaches the Bayes risk on every seed. DeepAR (large) sits more than three decades to its right on the log axis of training FLOPs, and stays well above the Bayes risk. Pro-MLP sits more than two decades to the Transformer's left, and still falls far below chance. [Switching](../settings/switching.md) defines the task.

```{include} figures/r6-flops.inc
```

**Size.** Nor does low risk need a large model: the Transformer has 2,658 parameters, and DeepAR (large) has about 200,000. Size does not set the cost either. Pro-MLP and the small DeepAR both have about 2,800 parameters, and their training FLOPs sit about four decades apart.

**Limit.** The agents differ in more than compute, so the figure does not show that compute has no effect. Within DeepAR, the large version sits about two decades to the right of the small one, and its late risk is lower. The figure counts training only, not prediction.

**Use it.** {doc}`../auto_examples/plot_size_and_cost` meters the training FLOPs of Pro-MLP on a short switching stream and reads its parameter count.

**Reproduce.**

```{include} figures/size-and-cost-reproduce.inc
```
