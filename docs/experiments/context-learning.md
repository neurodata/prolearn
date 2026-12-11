# Context learners also need time

A Transformer predicts from a context of recent samples. With time, it approaches the Bayes risk on the switching task. Without it, it stays at chance. [Settings](settings.md) defines the switching task, and [the Transformer page](../algorithms/transformer.md) the context learner.

```{include} figures/r3-context.inc
```

**Use it.** {doc}`../auto_examples/plot_context_learning` trains RoPE-TF and TF on a short switching stream with one sample per step.

**Reproduce.**

```{include} figures/context-learning-reproduce.inc
```
