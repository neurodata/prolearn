# Infinitely many tasks, if time is encoded right

On steep drift, the rule changes at every step and never repeats, so every step is a new task. A learner forecasts the drift only when its time features can extrapolate. Monomials of the step do, and Fourier features do not. On the switching task the roles reverse. [Settings](../settings/index.md) defines both tasks.

## Prospective learning works with infinitely many tasks

```{include} figures/r2-encoding.inc
```

On steep drift, Pro-MLP (Fourier) stays at chance. Pro-MLP (monomial) falls below the line of a boundary fitted midway within a few checkpoints, and stays near the Bayes risk for most of the run. On the switching task the two trade places. A tree cannot extend a trend with any encoding, so [the trees](trees.md) get a page of their own.

Fourier features repeat, so they can encode a rule that repeats but not one that keeps moving. Polynomials keep moving, so they can extend a trend past the steps seen but cannot repeat a switch.

**Use it.** {doc}`../auto_examples/plot_infinitely_many_tasks` trains Pro-MLP (monomial) and Pro-MLP (Fourier) on a short drifting stream.

**Reproduce.**

```{include} figures/infinitely-many-tasks-reproduce.inc
```
