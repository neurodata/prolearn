# Prospective learning works with infinitely many tasks

On drift the rule changes at every step and never repeats, so every step is a new task. An MLP that reads time still falls well below a boundary fitted midway. Without time it stays near chance. [Drift](../settings/steep-drift.md) defines the task.

```{include} figures/r2-drift.inc
```

**Use it.** {doc}`../auto_examples/plot_infinitely_many_tasks` trains Pro-MLP (monomial) and Pro-MLP (Fourier) on a short drifting stream.

**Reproduce.**

```{include} figures/infinitely-many-tasks-reproduce.inc
```
