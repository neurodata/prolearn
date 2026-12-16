# Reading time takes less compute than reading context

On the switching task with one sample per step, Pro-MLP's training FLOPs sit more than a decade below those of a Transformer of the same size, and nearly three decades below a GRU's. Pro-MLP reads the time as features, while the other two read a context of past samples. The saving has a price: the Transformer's late risk is lower on most seeds. Both end far below chance. [Switching](../settings/switching.md) defines the task.

```{include} figures/r6-flops.inc
```

**More compute is not enough.** DeepAR (large) trains on the most FLOPs, more than four decades to the Transformer's right, and stays well above the Bayes risk.

**Size.** Size does not explain the gap. Pro-MLP, the Transformer, the GRU and the small DeepAR each have about 2,700 parameters, and their training FLOPs span four decades.

**Limit.** The gaps hold for these training recipes. Pro-MLP and the Transformer stop early on the error over their latest steps. The Transformer's final fits take fewer gradient steps than Pro-MLP's on average, so its gap comes from the cost of each step. The GRU trains for a fixed 100 epochs at each checkpoint, about twice Pro-MLP's gradient steps, and no run here tests it with fewer. Pro-Forest is about as cheap as Pro-MLP, but Pro-Oblique Forest costs about a decade more. The figure counts training only, not prediction.

**Use it.** {doc}`../auto_examples/plot_size_and_cost` meters the training FLOPs of Pro-MLP on a short switching stream and reads its parameter count.

**Reproduce.**

```{include} figures/size-and-cost-reproduce.inc
```
