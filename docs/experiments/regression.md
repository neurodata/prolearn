# Regression works too

With time as an input, an MLP that predicts a real number approaches the Bayes risk on a stream whose slope switches every 10 steps. The same network without time stays at chance. It also differs in when it stops training: it validates on random steps, and the MLP with time on its latest ones. [Switching regression](../settings/switching-regression.md) defines the task, and {ref}`the evals page <evals-regression>` defines its score, the prospective squared error.

```{raw} html
<iframe src="../_static/switching-3d.html" title="Each sample by its time step, input and target, in a plot that rotates" style="width: 100%; height: 460px; border: 0;"></iframe>
```

_The first 40 steps of a stream with four samples per step. Drag to rotate. Each sheet is the true mean target. Task A's is solid, with filled samples. Task B's is dashed, with hollow samples, and tilts the other way._

Seen along the time axis, the two tasks' sheets cross, so they give the same input opposite mean targets. Without time, the best prediction is halfway between, 0.

```{include} figures/r9-regression.inc
```

Pro-MLP starts at chance and stays near it at first. It then falls steeply, and keeps falling more slowly to the end, still above the Bayes risk. MLP stays on the chance line. Each picks its number of epochs on the 20% of steps it holds out.

**Reproduce.**

```{include} figures/regression-reproduce.inc
```
