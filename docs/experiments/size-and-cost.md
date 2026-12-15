# Low risk does not need a large model

On the switching task with one sample per step, a Transformer with a few thousand parameters reaches lower risk than one with about a hundred thousand, at about a tenth of its training FLOPs. [Switching](../settings/switching.md) defines the task.

```{include} figures/r6-flops.inc
```

**Limit.** The two Transformers differ in more than size. The small one's rotary frequencies include the task's own period, and the large one's are the usual geometric ladder. Their training recipes differ too. So the figure shows that a small model can reach low risk, not that size alone sets it. Nor does it hold for each class: DeepAR stays near chance at about Pro-MLP's size.

Wall-clock time shrinks the gap in cost: Transformer (large) used about 3,300 times Pro-MLP's FLOPs but about 35 times its seconds, on hardware that varied across runs.

**Use it.** {doc}`../auto_examples/plot_size_and_cost` meters the training FLOPs of Pro-MLP on a short switching stream and reads its parameter count.

**Reproduce.**

```{include} figures/size-and-cost-reproduce.inc
```
