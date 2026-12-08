# Settings

A result rests on two things: the experiments that generate the data, and the eval that scores each learner on them.

## Synthetic experiments

Four simulated streams test the claims of the result pages, and a fifth tunes the learners. Two switch between two tasks, and two drift without repeating. Each pair has one sample per step in one setting, so the forecasters can read it as a series, and more in the other.

### Switching

Two tasks take turns. Each sees the same inputs, one number from one of two separate intervals. Task A labels the upper interval 1 and the lower interval 0, and task B flips both labels. The task switches every 10 steps, so the active rule depends on the time. {func}`prolearn.datasets.make_periodic` draws the stream and defines it exactly. It is the setting of Fig. 2 in Bai et al. (AGI 2025, arXiv 2507.07965).

- **`periodic-single`** holds one sample per step.
- **`periodic-poisson`** holds a Poisson number of samples per step, with mean 1, so some steps hold none.

Each run lasts $T = 500$ steps and is scored every 50 steps from step 0. Prospective risk weighs a horizon of $H = 200$ steps.

### Steep drift

Two classes sit on either side of a boundary that moves up at a constant rate, so the rule that maps an input to its label changes at every step and never repeats. Each class fills a unit interval 10 above or below the boundary, and the boundary moves 0.4 per step. {func}`prolearn.datasets.make_linear_drift` draws the stream and defines it exactly.

- **`linear-drift-steep`** holds 20 samples per step.
- **`linear-drift-steep-single`** holds one sample per step.

Each run lasts $T = 500$ steps and is scored every 50 steps from step 0. Prospective risk weighs a horizon of $H = 50$ steps, over which the boundary moves the whole gap between the classes. A boundary fitted midway between the classes at a checkpoint misplaces the lower class in the second half of the horizon. Its risk is a reference line on the drift figures. Tracking the drift without reading time does not beat it. Polynomial time features fit a window to the steps seen, so those arms skip the checkpoint at step 0.

### XOR Trunk

Each learner family's optimizer and rate are tuned on one stream that does not change, so the tuning does not touch the data of the result pages. Each sample has 51 coordinates. Each class is an equal mixture of two Gaussians with a shared diagonal covariance, whose means shrink and whose variances grow along the coordinates, after Trunk (1979, IEEE TPAMI). The classes mirror each other, as in XOR, so every linear rule is right half the time. One random rotation, the same for every seed, mixes the coordinates. {func}`prolearn.datasets.make_xor_trunk` draws the stream and defines it exactly.

- **`xor-trunk`** holds one sample per step, drawn the same way at every step.

Each run lasts $T = 500$ steps. Scored at step 500, its risk averages $K \times H = 20{,}000$ fresh samples. Prospective risk weighs a horizon of $H = 200$ steps. The Bayes risk, 13.0%, has a closed form, which {func}`prolearn.datasets.xor_trunk_bayes_risk` computes. Learners stop early after 30 epochs without a lower held-out error.

(block-parity)=
### Block parity

Each sample has $d$ coordinates: one block of each size $m$ from $m_{\min}$ to $m_{\max}$, then noise coordinates. Each coordinate is $x_{i} = \mu s_{i} + \varepsilon_{i}$, a random sign $s_{i}$ times the signal $\mu$ plus standard normal noise. Within each block, the signs multiply to the label, written as $\pm 1$, and the noise coordinates' signs are uniform. Any set of coordinates that holds no whole block says nothing of the label, so every linear rule is right half the time. The samples do not depend on the step. {func}`prolearn.datasets.make_block_parity` draws the stream.

Each sign's posterior mean given its coordinate is $\tanh(\mu x_{i})$. So a block of size $m$, used alone, has Bayes risk $R_{m} = (1 - a^{m})/2$, with $a$ the mean of $\lvert\tanh(\mu x)\rvert$ for $x \sim N(\mu, 1)$. $R_{m}$ grows with $m$, toward chance. Blocks used together add their evidence, so their Bayes risk falls below every $R_{m}$, and {func}`prolearn.datasets.block_parity_bayes_risk` computes it. A learner that finds only the blocks up to some size does no better than those blocks' Bayes risk together. Finding a block of size $m$ means searching among $\binom{d}{m}$ sets of coordinates, so larger blocks are harder to find.

- **`block-parity`** takes blocks of sizes 2 to 9, $d = 51$ and $\mu = 2$, with one sample per step for $T = 500$ steps and a horizon of $H = 200$ steps. It tunes the learner families, and no experiment runs it.

## Evals

An eval scores a learner on an experiment's stream. Every result page uses the same eval, prospective risk.

At each checkpoint, the learner stops and predicts the future. Prospective risk is the share of its predictions that are wrong over the next $H$ steps, weighted uniformly over the steps and averaged over $K = 100$ futures that continue the stream from that checkpoint. A learner that guesses scores chance, 0.5, and one that knows the rule at every step scores the Bayes risk, 0 in every setting here but XOR Trunk and block parity. [Evaluating a learner](../algorithms/evaluate.md) gives the algorithm, and {func}`prolearn.model_selection.evaluate_over_time` computes it. Each seed draws one stream, shared by every learner, so arms pair by seed.

## Learners

[The Algorithms index](../algorithms/index.md) describes every learner. Pro- marks a learner that reads time features, O an online learner, and RoPE- a Transformer that reads the step through rotary attention. A suffix names the time features, such as (Fourier) or (monomial).

(how-the-learners-are-tuned)=
### How the learners are tuned

Each family's hyperparameters come from [the tuning](../algorithms/tuning.md) on {ref}`block parity <block-parity>`, at its defaults. The target size $P^{\ast}$ is 2,786, Pro-MLP's parameter count, and the size tolerance $\varepsilon$ is 0.075. Round 1 searches five rates and three values on each other axis, 45 cells at 3 seeds each. Round 2 searches three values per axis, 27 cells at 5 seeds each. neurodata/prolearn#281 holds each grid and its risks.

| Family | Rate | Second axis | Third axis | Recipe |
| --- | --- | --- | --- | --- |
| MLP | AdaGrad rate | weight decay | hidden layers, one to three deep | one layer of 52, rate 0.3, weight decay 0.03 |
| GRU | AdaGrad rate | weight decay | hidden width, head width and layers | hidden 8, head 8, rate 0.3, weight decay 0.03 |
| Transformer | Muon rate scale | weight decay | width, feedforward width and blocks | width 20, feedforward 4, scale 16, weight decay 0.1 |
| Axis-aligned GBT | rate | least samples per leaf | leaves per tree, with the trees capped by the target | 7 leaves, 214 trees, rate 1, at least 10 samples per leaf |
| Oblique GBT | rate | projection density | directions per node | 31 leaves, 45 trees, rate 0.05, density 2, 1000 directions |

Every network fit stops early with patience 10, after at least 5 epochs.

DeepAR is not tuned. It is a likelihood forecaster built for real-valued series, so a recipe that makes it learn parity says little about the series it is built for. It takes `neuralforecast`'s defaults: Adam at a rate of 0.001, no weight decay, 1000 steps and no early stopping. It has two layers, at the width whose parameter count is closest to $P^{\ast}$.

At signal 2, each block of block parity has the Bayes risk below, alone and together with the smaller blocks. A learner that finds only the blocks up to some size does no better than that size's row.

| Block size | Alone | With every smaller block |
| --- | --- | --- |
| 2 | 4.45% | 4.45% |
| 3 | 6.52% | 1.15% |
| 4 | 8.50% | 0.40% |
| 5 | 10.4% | 0.16% |
| 6 | 12.2% | 0.077% |
| 7 | 13.9% | 0.040% |
| 8 | 15.6% | 0.023% |
| 9 | 17.1% | 0.014% |

## Reading the figures

- Curves show the median over seeds, and bands show the interquartile range. Neither is smoothed.
- Color marks the model:
  - Blue: MLPs
  - Red: trees
  - Green: Transformers
  - Orange: GRUs
  - Purple: DeepAR
  - Yellow: Chronos-2
- Each figure draws only the arms its point needs. [Generality](generality.md) holds the rest.
- Line style marks the one contrast a figure draws, and its legend names the arms:
  - Solid: the first, such as the arm with time, Fourier features or batch
  - Dashed: the second, such as the arm without time, monomials or online
- Line width marks size, where a figure contrasts it:
  - Thick: full size
  - Thin: small
- Markers only tell apart arms that share a color, line style and width.
- The risk axes stop a little above chance, and bands above that are cut off.
