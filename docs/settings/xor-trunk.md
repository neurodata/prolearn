# XOR Trunk

Each learner family's optimizer and rate are tuned on one stream that does not change, so the tuning does not touch the data of the result pages. Each sample has $d$ coordinates, indexed $i = 0, \ldots, d - 1$. Trunk (1979, IEEE TPAMI) gives the means $m_{i}$ and a diagonal covariance $\Sigma$, both scaled by $b$ and $\sigma$. Let $\tilde m$ be $m$ with its odd coordinates negated, and let $Q$ be one random rotation, the same for every seed:

$$
\begin{array}{l}
m_{i} = b / \sqrt{2i + 1}, \quad \Sigma_{ii} = \sigma^{2} / \sqrt{d - i} \\
y \sim \mathrm{Bernoulli}(1/2), \quad r \sim \mathrm{Uniform}\{-1, 1\} \\
z \mid y = 0 \sim N(r m, \Sigma), \quad z \mid y = 1 \sim N(r \tilde m, \Sigma) \\
x = Q z
\end{array}
$$

The classes mirror each other, as in XOR, so every linear rule is right half the time. The samples do not depend on the step. {func}`prolearn.datasets.make_xor_trunk` draws the stream, and {func}`prolearn.datasets.xor_trunk_bayes_risk` computes its Bayes risk in closed form.

```{image} /auto_examples/images/sphx_glr_plot_make_xor_trunk_001.svg
:alt: The first two coordinates before rotation, with the classes in opposite quadrants
:width: 360px
```

- **`xor-trunk`** takes $d = 51$, $b = 0.5$ and $\sigma = 1$, with one sample per step for $T = 500$ steps. Its Bayes risk is 13.0%.

Scored at step 500, its risk averages $K \times H = 20{,}000$ fresh samples. Prospective risk weighs a horizon of $H = 200$ steps. Learners stop early after 30 epochs without a lower held-out error. {doc}`The example </auto_examples/plot_make_xor_trunk>` draws the figure.
