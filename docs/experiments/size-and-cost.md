# Low risk does not need a large model

On the switching task with one sample per step, a Transformer with a few thousand parameters reaches lower risk than one with about a hundred thousand, at about a hundredth of its training FLOPs. [Switching](../settings/switching.md) defines the task.

```{include} figures/r6-flops.inc
```

**Limit.** Wall-clock time shrinks the gap: Pro-Transformer (large) used about 1,600 times Pro-MLP's FLOPs but about 5 times its seconds, on hardware that varied across runs.

**Use it.** {doc}`../auto_examples/plot_size_and_cost` meters the training FLOPs of Pro-MLP on a short switching stream and reads its parameter count.

**Reproduce.**

```{include} figures/size-and-cost-reproduce.inc
```
