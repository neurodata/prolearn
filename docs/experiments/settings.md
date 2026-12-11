# Settings

A result rests on two things: the experiments that generate the data, and the eval that scores each learner on them.

## Synthetic experiments

Six simulated streams test the claims of the result pages, and a seventh tunes the learners. Two switch between two tasks, and two drift without repeating. Each pair has one sample per step in one setting, so the forecasters can read it as a series, and more in the other. The fifth switches and drifts at once. The sixth switches among tasks by a hierarchical Markov process.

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

### Periodic drift

Two classes drift and switch at once. A fair coin picks a side $s_{t} = \pm 1$, and the input is $x_{t} = \epsilon t + \mu s_{t} + \varepsilon_{t}$, with $\varepsilon_{t}$ standard normal. So each side is a unit-variance Gaussian $\mu$ above or below a boundary that moves $\epsilon$ per step, and the two overlap. The task $k(t)$ switches every $P$ steps, as in the switching streams. In task 0 the lower side is labeled 1, and in task 1 the upper side. The boundary never returns, and the labels flip every $P$ steps, so a learner has to track both. {func}`prolearn.datasets.make_periodic_drift` draws the stream and defines it exactly.

- **`periodic-drift`** takes $\epsilon = 0.4$, $P = 10$ and $\mu = 2$, with 20 samples per step.

Each run lasts $T = 500$ steps and is scored every 50 steps from step 0. Prospective risk weighs a horizon of $H = 50$ steps. The Bayes rule labels by the side of the boundary and the task, and its risk is $\Phi(-\mu)$, 2.275%, at every step. Its arms are Pro-MLP with Fourier features, with monomials, and with both. The arms with monomials skip the checkpoint at step 0.

### XOR Trunk

Each learner family's optimizer and rate are tuned on one stream that does not change, so the tuning does not touch the data of the result pages. Each sample has 51 coordinates. Each class is an equal mixture of two Gaussians with a shared diagonal covariance, whose means shrink and whose variances grow along the coordinates, after Trunk (1979, IEEE TPAMI). The classes mirror each other, as in XOR, so every linear rule is right half the time. One random rotation, the same for every seed, mixes the coordinates. {func}`prolearn.datasets.make_xor_trunk` draws the stream and defines it exactly.

- **`xor-trunk`** holds one sample per step, drawn the same way at every step.

Each run lasts $T = 500$ steps. Scored at step 500, its risk averages $K \times H = 20{,}000$ fresh samples. Prospective risk weighs a horizon of $H = 200$ steps. The Bayes risk, 13.0%, has a closed form, which {func}`prolearn.datasets.xor_trunk_bayes_risk` computes. Learners stop early after 30 epochs without a lower held-out error.

### Hierarchical Markov

Scenario 3 of De Silva et al. (NeurIPS 2024, arXiv 2411.00109), as their code draws it. Each sample has two coordinates, each 1 to 2 in size, so it falls in one of four quadrants. A task gives one quadrant label 0 and the next quadrant label 1, going around the square, and each task shifts this one quadrant over. Tasks switch in blocks of 20 steps. The first 10 steps of a block start on one task and may jump to a second task, with probability 0.2 per step, and then stay. The last 10 steps hold a third task. The quadrant and the step's place in its block fix the label, so the Bayes risk is 0. Without the step, the quadrants in the middle of the cycle hold both labels. {func}`prolearn.datasets.make_hierarchical_markov` draws the stream and defines it exactly.

- **`hierarchical-markov`** holds one sample per step.

Each run lasts $T = 500$ steps and is scored every 50 steps from step 0. Prospective risk weighs a horizon of $H = 200$ steps.

(block-parity)=
### Block parity

Each sample has $d$ coordinates: one block of each size $m$ from $m_{\min}$ to $m_{\max}$, then noise coordinates. Each coordinate is $x_{i} = \mu s_{i} + \varepsilon_{i}$, a random sign $s_{i}$ times the signal $\mu$ plus standard normal noise. Within each block, the signs multiply to the label, written as $\pm 1$, and the noise coordinates' signs are uniform. Any set of coordinates that holds no whole block says nothing of the label, so every linear rule is right half the time. The samples do not depend on the step. {func}`prolearn.datasets.make_block_parity` draws the stream.

Each sign's posterior mean given its coordinate is $\tanh(\mu x_{i})$. So a block of size $m$, used alone, has Bayes risk $R_{m} = (1 - a^{m})/2$, with $a$ the mean of $\lvert\tanh(\mu x)\rvert$ for $x \sim N(\mu, 1)$. $R_{m}$ grows with $m$, toward chance. Blocks used together add their evidence, so their Bayes risk falls below every $R_{m}$, and {func}`prolearn.datasets.block_parity_bayes_risk` computes it. A learner that finds only the blocks up to some size does no better than those blocks' Bayes risk together. Finding a block of size $m$ means searching among $\binom{d}{m}$ sets of coordinates, so larger blocks are harder to find.

At signal 2, each block of block parity has the Bayes risk below, alone and together with the smaller blocks.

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

- **`block-parity`** takes blocks of sizes 2 to 9, $d = 51$ and $\mu = 2$, with one sample per step for $T = 500$ steps and a horizon of $H = 200$ steps. It tunes the learner families, and no experiment runs it.

(evals)=
## Evals

An eval scores a learner on an experiment's stream. Every result page uses the same eval, prospective risk.

At each checkpoint, the learner stops and predicts the future. Prospective risk is the share of its predictions that are wrong over the next $H$ steps, weighted uniformly over the steps and averaged over $K = 100$ futures that continue the stream from that checkpoint. A learner that guesses scores chance, 0.5, and one that knows the rule at every step scores the Bayes risk, 0 in every setting here but periodic drift, XOR Trunk and block parity. [Evaluating a learner](../algorithms/evaluate.md) gives the algorithm, and {func}`prolearn.model_selection.evaluate_over_time` computes it. Each seed draws one stream, shared by every learner, so arms pair by seed.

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
