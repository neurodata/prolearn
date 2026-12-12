# Prospective context learning

A [context learner](../algorithms/transformer.md) keeps the latest samples as a context, and predicts each query from that context. A Transformer reads time when it adds time features to each token or rotates attention by each token's step. A GRU reads each query's offset from the latest step in its context (#182). With time, the Transformers leave chance on both tasks, and without it the Transformer stays at chance on switching. [Settings](settings.md) defines both tasks.

The default Transformer has about a hundred thousand parameters. The small Transformer has one block of width 16 and a context of 8 samples. With Fourier features it has about as many parameters as Pro-MLP (#180).

## Transformers that read time reach the Bayes risk

```{include} figures/r3-switching.inc
```

RoPE-TF leaves chance first and falls steadily to the Bayes risk. Pro-TF stays at chance for most of the run, then drops to the Bayes risk within one checkpoint. TF, which reads no time, stays at chance. So does the GRU, which reads only each query's offset from its latest step.

## A GRU and a Transformer without time features

```{include} figures/r3-typical.inc
```

The GRU rolls forward to each query's step. TF rotates attention by each sample's step, at frequencies of the harmonic ladder that Pro-MLP's features use. Both have about Pro-MLP's number of parameters and read no time features.

## A GRU that reads time reaches the Bayes risk

```{include} figures/r3-gru.inc
```

Both GRUs take one tuned recipe (#274). Pro-GRU's inputs carry Fourier features of each step. It leaves chance after about 100 steps and ends near the Bayes risk. The GRU reads no time features and stays at chance.

## Even small Transformers can prospectively learn

```{include} figures/r3-small.inc
```

With Fourier features, the small Transformer drops to the Bayes risk a little earlier than the full-size one. With rotary steps, the small one stays near chance while the full-size one falls. With one sample per step, the small one's context of 8 spans fewer steps than the 10 between switches.

## Context learners that read time reach the Bayes risk on drift

```{include} figures/r3-drift.inc
```

TF, without time, starts below chance, swings, and ends a little below the line of a boundary fitted midway, where OMLP levels off. So by the pages' rule TF beats that line, though no time feature tells it the step. These runs do not show whether its context carries the drift. Pro-TF (monomial) forecasts the drift as Pro-MLP (monomial) does, with a rise between checkpoints in the middle of the run. RoPE-TF swings between the Bayes risk and chance from checkpoint to checkpoint. These runs do not show why. The GRU reaches the Bayes risk within two checkpoints and stays there. Its query offsets carry that result: with every offset set to 1, its error on the same futures rises far above the Bayes risk.

**Use it.** {doc}`../auto_examples/plot_context_learning` trains RoPE-TF and TF on a short switching stream with one sample per step.

**Reproduce.**

```{include} figures/context-learning-reproduce.inc
```
