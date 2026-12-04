# Prospective learning works, no time fails

A learner that reads time leaves chance on a task whose rule changes with time, and the same learner without time stays at chance. The claim holds for MLPs and trees on the switching task, and for MLPs on steep drift. [Settings](settings.md) defines both tasks.

```{include} figures/r1-risk.inc
```

On the switching task, the learners without time sit on the chance line throughout. They see each input labeled both ways in equal measure, so no rule of the input alone beats a coin. Pro-Forest leaves chance first and falls steeply to near the Bayes risk. Pro-MLP stays at chance longer, then falls as steeply and ends beside it.

On steep drift, MLP also stays at chance, while Pro-MLP (monomial) falls to the Bayes risk within a few checkpoints. It stays there for most of the run, and rises again on some seeds at the last checkpoints. [Infinitely many tasks](infinitely-many-tasks.md) shows why the monomials, and not the Fourier features, carry the drift.

## Use it

{doc}`../auto_examples/plot_prospective_learning` trains Pro-Forest and Forest on a short switching stream and draws their prospective risk.

## Reproduce

```{include} figures/prospective-learning-reproduce.inc
```
