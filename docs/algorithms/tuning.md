# Tuning a learner family

A learner family can be tuned once, at a target size, on a tuning setting that no experiment uses.

## Tuning at a target size

Searches two rounds of grids over three axes, each cell at a parameter count near a target. Round 2 centers on round 1's best cell.

**Input:**

- a learner family, for example an MLP or gradient-boosted trees, with a finite set $\mathcal A$ of architectures, such as a network's layers and widths
- $P : \mathcal A \to \mathbb Z_{>0}$: the size of each architecture
- $P^{\ast} \in \mathbb Z_{>0}$: the target size
- $\varepsilon \in [0, 1)$: the size tolerance, as a share of $P^{\ast}$
- three axes, $j = 1, 2, 3$, with round 1's values $\Lambda_{j}^{(1)}$, a finite set of numbers, or of architectures on a network's architecture axis
- $E_{1}, E_{2} \in \mathbb Z_{>0}$: the seeds per cell in each round
- the tuning setting, with $T \in \mathbb Z_{>0}$ steps

**Output:**

- $\lambda^{\ast}$: the recipe, one value on each axis

1. **match:** keep only architectures $a$ with $\vert P(a) - P^{\ast}\vert \le \varepsilon P^{\ast}$ `# a network counts its parameters. Trees count their nodes`
    - a network: $P(a)$ counts its parameters at the setting's input width
    - boosted trees with $\nu \in \mathbb Z_{>0}$ leaves per tree: each tree has $\nu$ leaves and $\nu - 1$ splits, and $I = \lfloor P^{\ast} / (2\nu - 1) \rfloor$ trees at most
2. **for** $u = 1, 2$ **do**
    1. **evaluate:** for each cell $\lambda$ in the grid $\mathcal G_{u}$, every combination of one value from each of $\Lambda_{1}^{(u)}$, $\Lambda_{2}^{(u)}$ and $\Lambda_{3}^{(u)}$, and each seed $e = 1, \ldots, E_{u}$, with risks $\hat R : \mathcal G_{u} \times \lbrace 1, \ldots, E_{u}\rbrace$ $\to [0, 1]$
        - $\hat R(\lambda, e) \gets \frac{1}{N} \sum_{n = 1}^{N} \mathbf 1\left[\hat y_{n} \ne y_{n}\right]$ over $N \in \mathbb Z_{>0}$ fresh test samples, with $\hat y_{n} \in \mathcal Y$ the prediction of the [learner](learner.md) trained on the setting's $T$ steps with values $\lambda$ and seed $e$
    2. **choose:** $\lambda^{(u)} \gets \arg\min_{\lambda \in \mathcal G_{u}}$ $\frac{1}{E_{u}} \sum_{e = 1}^{E_{u}} \hat R(\lambda, e)$
    3. **center:** **if** $u = 1$ **then** for each axis $j$, with $\lambda_{j}^{(1)}$ the value of $\lambda^{(1)}$ on it and $\rho_{j} > 1$ the ratio between neighbors in $\Lambda_{j}^{(1)}$
        - $\lambda_{j}^{(1)}$ inside $\Lambda_{j}^{(1)}$: $\Lambda_{j}^{(2)}$ holds $\lambda_{j}^{(1)}$ times $\rho_{j}^{-1/2}$, one and $\rho_{j}^{1/2}$ `# half round 1's step`
        - $\lambda_{j}^{(1)}$ the largest of $\Lambda_{j}^{(1)}$: $\Lambda_{j}^{(2)}$ holds $\lambda_{j}^{(1)}$ times one, $\rho_{j}$ and $\rho_{j}^{2}$ `# the smallest is mirrored`
        - a network's architecture axis: $\Lambda_{j}^{(2)} = \Lambda_{j}^{(1)}$
3. **end for**
4. $\lambda^{\ast} \gets \lambda^{(2)}$

Round 2's values round to 1, 2, 3 or 5 times a power of ten. An axis whose round 1 values have no even ratio, such as one that holds 0, steps by half a decade, $\rho_{j} = \sqrt{10}$. Where a step would leave an axis's range, such as fewer than two leaves, round 2 takes three values between the edge and the range's bound.

Size matching fixes the size and leaves the shape to the search. A network's architecture axis holds shapes of different depths, each at the width whose count is closest to $P^{\ast}$. Shapes that also vary a head or a feedforward layer spread more widely within $\varepsilon$. Boosted trees match by nodes, since building nodes sets their training cost, not a parameter count.

Every fit stops early as the [learner](learner.md) does. It holds out the latest 20% of steps, chooses the iteration count by 0-1 loss, and refits on every step.

**Code.** {func}`prolearn.model_selection.evaluate_over_time` runs each cell.
