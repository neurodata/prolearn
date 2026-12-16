# Context agents approach the Bayes risk

A context agent predicts each query from a context of recent samples. The Transformer rotates attention by each sample's offset from the query, and the GRU ticks forward from the context's last step to the query's step, once per step. Neither reads time features. At about Pro-MLP's size, both fall below chance on the switching task and approach the Bayes risk. [Switching](../settings/switching.md) defines the task, and [the GRU](../algorithms/gru.md) and [Transformer](../algorithms/transformer.md) pages the two agents.

```{include} figures/r3-context.inc
```

**Use it.** {doc}`../auto_examples/plot_context_learning` trains RoPE-Transformer and Transformer on a short switching stream with one sample per step.

**Reproduce.**

```{include} figures/context-learning-reproduce.inc
```
