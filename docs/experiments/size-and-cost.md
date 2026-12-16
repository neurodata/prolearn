# Reading time takes hundreds of times less compute than reading context

On the switching task with one sample per step, Pro-MLP trains on about 300 times fewer FLOPs than a Transformer of the same size, and about 500 times fewer than a GRU. Pro-MLP reads the time as features, while the other two read a context of past samples. The saving has a price: the Transformer reaches the Bayes risk on every seed, and Pro-MLP ends above it, though far below chance. [Switching](../settings/switching.md) defines the task.

```{include} figures/r6-flops.inc
```

**More compute is not enough.** DeepAR (large) trains on the most FLOPs, more than three decades to the Transformer's right, and stays well above the Bayes risk.

**Size.** Size does not explain the gap. Pro-MLP, the Transformer, the GRU and the small DeepAR each have about 2,700 parameters, and their training FLOPs span four decades.

**Limit.** The ratios hold for these training recipes. Pro-MLP stops early, while the Transformer and the GRU train for a fixed 100 epochs at each checkpoint, and no run here tests them with fewer. They take about twice Pro-MLP's gradient steps, so most of the gap is the cost of each step. Pro-Forest is about as cheap as Pro-MLP, but Pro-Oblique Forest costs about a decade more. The figure counts training only, not prediction.

**Use it.** {doc}`../auto_examples/plot_size_and_cost` meters the training FLOPs of Pro-MLP on a short switching stream and reads its parameter count.

**Reproduce.**

```{include} figures/size-and-cost-reproduce.inc
```
