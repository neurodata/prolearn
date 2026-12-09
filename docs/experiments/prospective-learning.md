# Prospective learning works, no time fails

A learner that reads time leaves chance on a task whose rule switches with time, and the same learner without time stays at chance. The figure shows it for the MLP on the switching task. [Generality](generality.md) shows it for the other families. [Settings](settings.md) defines the task.

## An MLP that reads time comes near the Bayes risk

```{include} figures/r1-risk.inc
```

MLP (tuned) sits on the chance line throughout. It sees each input labeled both ways in equal measure, so no rule of the input alone beats a coin. Pro-MLP (tuned) stays near chance for the first checkpoints, then falls steeply, and levels off near the Bayes risk. Its curve is not monotone, since the learner refits from new parameters at each checkpoint.

## Use it

{doc}`../auto_examples/plot_prospective_learning` trains Pro-Forest and Forest on a short switching stream and draws their prospective risk.

## Reproduce

```{include} figures/prospective-learning-reproduce.inc
```
