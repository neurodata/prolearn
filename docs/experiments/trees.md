# Trees need time features that repeat

A tree splits on thresholds of its inputs, so it predicts a constant past the largest input it has seen. Fourier features repeat, so every future step maps back into the range a tree has seen. Monomials keep growing, so a future step falls past every threshold. A tree therefore learns a task that repeats, with Fourier features, and no encoding lets it extend a trend. [Settings](../settings/index.md) defines both tasks.

## Forests can also do prospective learning with repeating tasks

```{include} figures/r7-trees.inc
```

With Fourier features the forest leaves chance on the switching task, and with monomials it does not. On steep drift, it stays at chance with either.

**Reproduce.**

```{include} figures/trees-reproduce.inc
```
