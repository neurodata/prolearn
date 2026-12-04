# Prospective context learning

A [context learner](../algorithms/transformer.md) keeps the latest samples as a context, and predicts each query from that context. A Transformer reads time when it adds time features to each token or rotates attention by each token's step. A GRU reads each query's offset from the latest step in its context (#182). With time, the Transformers leave chance on both tasks, and without it the Transformer stays at chance on switching. [Settings](settings.md) defines both tasks.

The default Transformer has about a hundred thousand parameters. The small Transformer has one block of width 16 and a context of 8 samples. With Fourier features it has about as many parameters as Pro-MLP (#180). RoPE-TF (small, context 64) keeps the small size with the default context of 64.

```{include} figures/r3-switching.inc
```

RoPE-TF leaves chance first and falls steadily to the Bayes risk. Pro-TF stays at chance for most of the run, then drops to the Bayes risk within one checkpoint. The GRU stays at chance on the switching task ([Online learning](online-learning.md), [Generality](generality.md)).

```{include} figures/r3-small.inc
```

Pro-TF (small) drops to the Bayes risk earlier than Pro-TF. RoPE-TF (small) stays near chance. With one sample per step, its context of 8 spans fewer steps than the 10 between switches. With a context of 64 it leaves chance but swings between checkpoints, so the context accounts for part of the gap to RoPE-TF, and the size for the rest.

```{include} figures/r3-drift.inc
```

TF, without time, starts below chance, swings, and ends a little below the line of a boundary fitted midway, where OMLP levels off. So by the pages' rule TF beats that line, though no time feature tells it the step. These runs do not show whether its context carries the drift. Pro-TF (monomial) forecasts the drift as Pro-MLP (monomial) does, with a rise between checkpoints in the middle of the run. RoPE-TF swings between the Bayes risk and chance from checkpoint to checkpoint, and RoPE-TF (small) swings below chance. These runs do not show why. The GRU reaches the Bayes risk within two checkpoints and stays there. Its query offsets carry that result: with every offset set to 1, its error on the same futures rises far above the Bayes risk.

## Use it

{doc}`../auto_examples/plot_context_learning` trains RoPE-TF and TF on a short switching stream with one sample per step.

## Reproduce

```{include} figures/context-learning-reproduce.inc
```
