# XOR Trunk

Each learner family's optimizer and rate are tuned on one stream that does not change, so the tuning does not touch the data of the result pages. Each sample has 51 coordinates. Each class is an equal mixture of two Gaussians with a shared diagonal covariance, whose means shrink and whose variances grow along the coordinates, after Trunk (1979, IEEE TPAMI). The classes mirror each other, as in XOR, so every linear rule is right half the time. One random rotation, the same for every seed, mixes the coordinates. {func}`prolearn.datasets.make_xor_trunk` draws the stream and defines it exactly.

- **`xor-trunk`** holds one sample per step, drawn the same way at every step.

Each run lasts $T = 500$ steps. Scored at step 500, its risk averages $K \times H = 20{,}000$ fresh samples. Prospective risk weighs a horizon of $H = 200$ steps. The Bayes risk, 13.0%, has a closed form, which {func}`prolearn.datasets.xor_trunk_bayes_risk` computes. Learners stop early after 30 epochs without a lower held-out error.
