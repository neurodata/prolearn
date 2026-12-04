# Infinitely many tasks, if time is encoded right

On steep drift, the rule changes at every step and never repeats, so every step is a new task. A learner forecasts the drift only when its time features can extrapolate. Monomials of the step do, and Fourier features do not. On the switching task the roles reverse. [Settings](settings.md) defines both tasks.

```{include} figures/r2-drift.inc
```

MLP and Pro-MLP (Fourier) stay at chance. OMLP, without time, leaves chance by its first checkpoint and levels off near the risk of a boundary fitted midway: it tracks where the classes are, but cannot place them in the future. Pro-MLP (monomial) falls below that line within a few checkpoints and stays near the Bayes risk for most of the run.

```{include} figures/r2-encoding.inc
```

Fourier features repeat, so they can encode a rule that repeats but not one that keeps moving. Polynomials keep moving, so they can extend a trend past the steps seen but cannot repeat a switch. On drift, the monomial and Legendre features read polynomials on the same window. The MLP's first layer is linear in its inputs and has a bias, so with either basis it can form any polynomial of degree 4 or less in the step. The gap between the two arms therefore comes from training, not from what the features can express. These runs do not show which part of training causes it.

The online MLPs separate the features from batch training. Pro-OMLP (monomial) reaches the Bayes risk too, while OMLP does not. [Online learning](online-learning.md) draws them.

## Use it

{doc}`../auto_examples/plot_infinitely_many_tasks` trains Pro-MLP (monomial) and Pro-MLP (Fourier) on a short drifting stream.

## Reproduce

```{include} figures/infinitely-many-tasks-reproduce.inc
```
