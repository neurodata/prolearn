# Tuning a learner family

Each learner family is tuned once, at a matched size, on a tuning setting that no experiment uses. The tuned values become the family's recipe in every experiment. The search and its numbers are in neurodata/prolearn#281, questions Q31 to Q49.

The tuning setting is `block-parity-2`, block parity at signal 2 (neurodata/prolearn#318). Its 51 inputs come in blocks of 2 to 9 coordinates, then 7 noise coordinates. Each block's sign product is the label, so every linear rule scores chance. The samples do not depend on the step, so it tunes learning, not prediction of change. Its 51 inputs match Pro-MLP's input width, $x$ plus 50 Fourier features, so an MLP of Pro-MLP's shape has Pro-MLP's 2,786 parameters there.

## Algorithm: tuning at a matched size

Searches two rounds of grids over three axes, each cell at a parameter count near Pro-MLP's. Round 2 centers on round 1's best cell.

**Input:**

- a learner family, for example an MLP or gradient-boosted trees, with its parameter count $P(a)$ for each architecture $a$
- $P^{\ast}$: the target count, Pro-MLP's 2,786
- $\varepsilon$: the size tolerance
- three axes, $j = 1, 2, 3$, with round 1's values $\Lambda_{j}^{(1)}$
- $E_{1}$ and $E_{2}$: the seeds per cell in each round
- the tuning setting, with $T$ steps

**Output:**

- $\lambda^{\ast}$: the recipe, one value on each axis


1. **match:** keep only architectures $a$ with $\vert P(a) - P^{\ast}\vert \le \varepsilon P^{\ast}$ `# a network counts its parameters. Trees count their nodes`
    - a network: $P(a)$ counts its parameters at the setting's input width
    - boosted trees with $\nu$ leaves per tree: each tree has $\nu$ leaves and $\nu - 1$ splits, and $I = \lfloor P^{\ast} / (2\nu - 1) \rfloor$ trees at most
2. **for** $u = 1, 2$ **do**
    1. **evaluate:** for each cell $\lambda$ in $\mathcal G_{u}$, the product of $\Lambda_{1}^{(u)}$, $\Lambda_{2}^{(u)}$ and $\Lambda_{3}^{(u)}$, and each seed $e = 1, \ldots, E_{u}$
        - $\hat R_{T}(\lambda, e) \gets$ the prospective risk at $t = T$ alone, from the [evaluation](evaluate.md) of the [learner](learner.md) with values $\lambda$ and seed $e$
    2. **choose:** $\lambda^{(u)} \gets \arg\min_{\lambda \in \mathcal G_{u}}$ $\bar R(\lambda)$, with $\bar R(\lambda)$ the mean over seeds of $\hat R_{T}(\lambda, e)$
    3. **center:** **if** $u = 1$ **then** for each axis $j$, with $\rho_{j}$ the ratio between neighbors in $\Lambda_{j}^{(1)}$
        - $\lambda_{j}^{(1)}$ inside $\Lambda_{j}^{(1)}$: $\Lambda_{j}^{(2)}$ holds $\lambda_{j}^{(1)}$ times $\rho_{j}^{-1/2}$, one and $\rho_{j}^{1/2}$ `# half round 1's step`
        - $\lambda_{j}^{(1)}$ the largest of $\Lambda_{j}^{(1)}$: $\Lambda_{j}^{(2)}$ holds $\lambda_{j}^{(1)}$ times one, $\rho_{j}$ and $\rho_{j}^{2}$ `# the smallest is mirrored`
        - the networks' architecture axis: $\Lambda_{j}^{(2)} = \Lambda_{j}^{(1)}$
3. **end for**
4. $\lambda^{\ast} \gets \lambda^{(2)}$

Round 2's values are rounded to 1, 2, 3 or 5 times a power of ten. Three axes departed from the step rule. Weight decay ran 0, 0.0001 and 0.01 in round 1, with no even ratio, so round 2 took half-decade steps up from 0.01. The axis-aligned trees' leaves ran down from 7 as 3, 5 and 7, since round 1's ratio would go below one leaf. The oblique trees' directions ran up from 1000 as 1000, 2000 and 5000, finer than round 1's ratio of 5.

Size matching fixes the size and leaves the shape to the search. The MLP's shapes take, at each depth, the width whose count is closest to $P^{\ast}$. The GRU's and the Transformer's shapes vary the head or the feedforward layer as well, so their counts spread wider. The boosted trees match by nodes, since their training cost is set by building each node, not by a parameter count.

Every fit stops early as the [learner](learner.md) does. It holds out the latest 20% of steps, chooses the iteration count by 0-1 loss, and refits on every step.

The grids used $\varepsilon < 0.075$, $E_{1} = 3$ and $E_{2} = 5$, with five rates and three values on each other axis in round 1, and three values per axis in round 2. That is 45 cells in round 1 and 27 in round 2.

**Code.** {func}`prolearn.model_selection.evaluate_over_time` runs each cell, scored at its last checkpoint alone.

## The axes and the recipes

| Family | Rate | Second axis | Third axis | Recipe |
| --- | --- | --- | --- | --- |
| MLP | AdaGrad rate | weight decay | one hidden layer of 52, two of 32, three of 26 | one layer of 52, rate 0.3, weight decay 0.03 |
| GRU | AdaGrad rate | weight decay | hidden 6 with head 16, hidden 8 with head 8, two layers of hidden 6 with head 8 | hidden 8, head 8, rate 0.3, weight decay 0.03 |
| Transformer | Muon rate scale | weight decay | width 20 with feedforward 4, width 16 with feedforward 32, two blocks of width 12 with feedforward 24 | width 20, feedforward 4, scale 16, weight decay 0.1 |
| Axis-aligned GBT | rate | least samples per leaf | 3, 5, 7, 31 or 127 leaves, at most 557, 309, 214, 45 or 11 trees | 7 leaves, 214 trees, rate 1, at least 10 samples per leaf |
| Oblique GBT | rate | projection density | directions per node | 31 leaves, 45 trees, rate 0.05, density 2, 1000 directions |

The Transformer's grid was flat within the noise across seeds, and its recipe sits on round 2's edge in both rate and weight decay.

DeepAR is not tuned. It is a likelihood forecaster built for real-valued series, so a recipe that makes it learn parity says little about the series it was built for. It takes `neuralforecast`'s defaults: Adam at a rate of 0.001, no weight decay, 1000 steps and no early stopping. Its size is matched as step 1 matches a network, with two layers at the width closest to $P^{\ast}$.
