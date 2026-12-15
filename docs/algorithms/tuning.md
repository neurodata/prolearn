# Tuning a learner family

A learner family can be tuned once, at a target size, on a tuning setting that no experiment uses. {ref}`Block parity <block-parity>` is the tuning setting. Two tuned recipes appear in figures: Pro-MLP and MLP on the switching task with Poisson samples, and Pro-Oblique Forest. The other learners take the defaults that {doc}`the algorithms page <index>` gives.

## Algorithm: tuning at a target size

The symbols below are the tuning's own. The rest are on {doc}`the notation page <notation>`.

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $\mathcal A$ | the family's architectures, a finite set |
| $a \in \mathcal A$ | an architecture: a network's layers and widths, or the trees' leaves and count |
| $P : \mathcal A \to \mathbb Z_{>0}$ | $P(a)$ is the size of architecture $a$: a network's parameters at the setting's input width, or the trees' nodes |
| $P^{\ast} \in \mathbb Z_{>0}$ | the target size |
| $\varepsilon \in [0, 1)$ | the size tolerance, as a share of $P^{\ast}$ |
| $\nu \in \mathbb Z_{>0}$ | leaves per tree |
| $u \in \lbrace 1, 2\rbrace$ | the round of the search |
| $j \in \lbrace 1, 2, 3\rbrace$ | the axis of the grid |
| $\Lambda_{j}^{(u)}$ | the values of axis $j$ in round $u$, a finite subset of $\mathbb R$, or of $\mathcal A$ on a network's architecture axis |
| $\rho_{j} \in (1, \infty)$ | the ratio between neighboring values of $\Lambda_{j}^{(1)}$ |
| $\mathcal G_{u} = \Lambda_{1}^{(u)} \times \Lambda_{2}^{(u)} \times \Lambda_{3}^{(u)}$ | the grid of round $u$ |
| $\lambda \in \mathcal G_{u}$ | a cell, one value on each axis |
| $E_{u} \in \mathbb Z_{>0}$, $e \in \lbrace 1, \ldots, E_{u}\rbrace$ | the seeds per cell in round $u$, and the seed |
| $\hat R : \mathcal G_{u} \times \lbrace 1, \ldots, E_{u}\rbrace \to [0, 1]$ | $\hat R(\lambda, e)$ is the risk of cell $\lambda$ with seed $e$, on fresh test samples |
| $\bar R : \mathcal G_{u} \to [0, 1]$ | $\bar R(\lambda)$ is the mean of $\hat R(\lambda, e)$ over seeds |
| $\lambda^{(u)} \in \mathcal G_{u}$, $\lambda_{j}^{(u)} \in \Lambda_{j}^{(u)}$ | the best cell of round $u$, and its value on axis $j$ |
| $\lambda^{\ast} \in \mathcal G_{2}$ | the recipe |
```


Searches two rounds of grids over three axes, each cell at a parameter count near a target. Round 2 centers on round 1's best cell.

**Input:**

- a learner family, for example an MLP or gradient-boosted trees, with its size $P(a) \in \mathbb Z_{>0}$ for each architecture $a \in \mathcal A$
- $P^{\ast} \in \mathbb Z_{>0}$: the target size
- $\varepsilon \in [0, 1)$: the size tolerance
- three axes, $j = 1, 2, 3$, with round 1's values $\Lambda_{j}^{(1)}$
- $E_{1}, E_{2} \in \mathbb Z_{>0}$: the seeds per cell in each round
- the tuning setting, with $T \in \mathbb Z_{>0}$ steps

**Output:**

- $\lambda^{\ast} \in \mathcal G_{2}$: the recipe, one value on each axis

1. **match:** keep only architectures $a$ with $\vert P(a) - P^{\ast}\vert \le \varepsilon P^{\ast}$ `# a network counts its parameters. Trees count their nodes`
    - a network: $P(a)$ counts its parameters at the setting's input width
    - boosted trees with $\nu$ leaves per tree: each tree has $\nu$ leaves and $\nu - 1$ splits, and $I = \lfloor P^{\ast} / (2\nu - 1) \rfloor$ trees at most
2. **for** $u = 1, 2$ **do**
    1. **evaluate:** for each cell $\lambda$ in $\mathcal G_{u}$, every combination of one value from each of $\Lambda_{1}^{(u)}$, $\Lambda_{2}^{(u)}$ and $\Lambda_{3}^{(u)}$, and each seed $e = 1, \ldots, E_{u}$
        - $\hat R(\lambda, e) \gets$ the risk on fresh test samples of the [learner](learner.md), trained on the setting's $T$ steps with values $\lambda$ and seed $e$
    2. **choose:** $\lambda^{(u)} \gets \arg\min_{\lambda \in \mathcal G_{u}}$ $\bar R(\lambda)$, with $\bar R(\lambda)$ the mean over seeds of $\hat R(\lambda, e)$
    3. **center:** **if** $u = 1$ **then** for each axis $j$, with $\rho_{j}$ the ratio between neighbors in $\Lambda_{j}^{(1)}$
        - $\lambda_{j}^{(1)}$ inside $\Lambda_{j}^{(1)}$: $\Lambda_{j}^{(2)}$ holds $\lambda_{j}^{(1)}$ times $\rho_{j}^{-1/2}$, one and $\rho_{j}^{1/2}$ `# half round 1's step`
        - $\lambda_{j}^{(1)}$ the largest of $\Lambda_{j}^{(1)}$: $\Lambda_{j}^{(2)}$ holds $\lambda_{j}^{(1)}$ times one, $\rho_{j}$ and $\rho_{j}^{2}$ `# the smallest is mirrored`
        - a network's architecture axis: $\Lambda_{j}^{(2)} = \Lambda_{j}^{(1)}$
3. **end for**
4. $\lambda^{\ast} \gets \lambda^{(2)}$

Round 2's values round to 1, 2, 3 or 5 times a power of ten. An axis whose round 1 values have no even ratio, such as one that holds 0, steps by half a decade, $\rho_{j} = \sqrt{10}$. Where a step would leave an axis's range, such as fewer than two leaves, round 2 takes three values between the edge and the range's bound.

Size matching fixes the size and leaves the shape to the search. A network's architecture axis holds shapes of different depths, each at the width whose count is closest to $P^{\ast}$. Shapes that also vary a head or a feedforward layer spread more widely within $\varepsilon$. Boosted trees match by nodes, since building nodes sets their training cost, not a parameter count.

Every fit stops early as the [learner](learner.md) does. It holds out the latest 20% of steps, chooses the iteration count by 0-1 loss, and refits on every step.

**Code.** {func}`prolearn.model_selection.evaluate_over_time` runs each cell, and scores only its fit on all $T$ steps.

## Recipes

Each recipe comes from the algorithm above, run on {ref}`block parity <block-parity>` at its defaults. The target size $P^{\ast}$ is 2,786, Pro-MLP's parameter count, and the size tolerance $\varepsilon$ is 0.075. Round 1 searches five rates and three values on each other axis, 45 cells at 3 seeds each. Round 2 searches three values per axis, 27 cells at 5 seeds each.

| Family | Rate | Second axis | Third axis | Recipe |
| --- | --- | --- | --- | --- |
| MLP | AdaGrad rate | weight decay | hidden layers, one to three deep | one layer of 52, rate 0.3, weight decay 0.03 |
| Oblique GBT | rate | projection density | directions per node | 31 leaves, 45 trees, rate 0.05, density 2, 1000 directions |

Every network fit stops early with patience 10, after at least 5 epochs.

DeepAR is not tuned. It is a likelihood forecaster built for real-valued series, so a recipe that makes it learn parity says little about the series it is built for. It takes `neuralforecast`'s defaults: Adam at a rate of 0.001, no weight decay, 1000 steps and no early stopping. DeepAR has one recurrent layer of 24 units, about Pro-MLP's size, and DeepAR (large) has the default two layers of 128.
