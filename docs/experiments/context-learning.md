# Context learners also need time

A Transformer and a GRU each predict from a context of recent samples. With time, each approaches the Bayes risk on the switching task. Without it, each stays at chance. [Settings](settings.md) defines the switching task, and [the Transformer page](../algorithms/transformer.md) the context learners.

```{include} figures/r3-context.inc
```

**Use it.** {doc}`../auto_examples/plot_context_learning` trains RoPE-TF and TF on a short switching stream with one sample per step.

**Reproduce.**

```{include} figures/context-learning-reproduce.inc
```
