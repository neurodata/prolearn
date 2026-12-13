(block-parity)=
# Block parity

Each sample has $d$ coordinates: one block $B_{m}$ of each size $m$ from $m_{\min}$ to $m_{\max}$, then noise coordinates. Each coordinate $x_{i}$ is a random sign $s_{i}$ times the signal $\mu$, plus standard normal noise. Within each block, the signs multiply to the label, written as $\pm 1$, and the noise coordinates' signs are uniform:

$$
\begin{array}{l}
y \sim \mathrm{Bernoulli}(1/2) \\
s \sim \mathrm{Uniform}\left\{s \in \{-1, 1\}^{d} : \prod_{i \in B_{m}} s_{i} = 2y - 1 \text{ for each } m\right\} \\
x_{i} = \mu s_{i} + \varepsilon_{i}, \quad \varepsilon_{i} \sim N(0, 1)
\end{array}
$$

Any set of coordinates that holds no whole block says nothing of the label, so every linear rule is right half the time. The samples do not depend on the step. {func}`prolearn.datasets.make_block_parity` draws the stream.

```{image} /auto_examples/images/sphx_glr_plot_make_block_parity_001.svg
:alt: The two coordinates of the size-2 block, with the classes in opposite quadrants
:width: 360px
```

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

- **`block-parity`** takes blocks of sizes 2 to 9, $d = 51$ and $\mu = 2$, with one sample per step for $T = 500$ steps and a horizon of $H = 200$ steps. It tunes the learner families, and no experiment runs it. {doc}`The example </auto_examples/plot_make_block_parity>` draws the figure.
