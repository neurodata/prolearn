(block-parity)=
# Block parity

```{image} /auto_examples/images/sphx_glr_plot_make_block_parity_001.svg
:alt: Scatter plots of each pair of the first five coordinates, where only the pair that makes the size-2 block separates the classes
```

*The first five coordinates against each other, with each one's histogram on the diagonal. The size-2 block's pair puts the classes in opposite quadrants. No other pair tells the classes apart, since the size-3 block shows the label only through all three of its coordinates.*

Each sample has $D_{x} \in \mathbb Z_{>0}$ coordinates. They hold one block $B_{m} \subset \lbrace 1, \ldots, D_{x} \rbrace$ of each size $m$ from $m_{\min}$ to $m_{\max}$, then noise coordinates. No two blocks overlap. Each coordinate $x_{d}$, for $d = 1, \ldots, D_{x}$, is a random sign $s_{d}$ times the signal $\mu \in \mathbb R$, plus standard normal noise. Within each block, the signs multiply to the label, written as $\pm 1$, and the noise coordinates' signs are uniform:

$$
\begin{array}{ll}
y \sim \mathrm{Bernoulli}(1/2) & \in \lbrace 0, 1 \rbrace \\
s \sim \mathrm{Uniform}\left\lbrace s : \prod_{d \in B_{m}} s_{d} = 2y - 1 \text{ for each } m \right\rbrace & \in \lbrace -1, 1 \rbrace^{D_{x}} \\
\varepsilon_{d} \sim \mathcal N(0, 1) & \in \mathbb R \\
x_{d} = \mu s_{d} + \varepsilon_{d} & \in \mathbb R
\end{array}
$$

Any set of coordinates that holds no whole block says nothing of the label, so every linear rule is right half the time. The samples do not depend on the step. {func}`prolearn.datasets.make_block_parity` draws the stream.

Each sign's posterior mean given its coordinate is $\tanh(\mu x_{d})$. So a block of size $m$, used alone, has Bayes risk $R_{m} = (1 - a^{m})/2$, with $a \in [0, 1)$ the mean of $\lvert\tanh(\mu x_{d})\rvert$ for $x_{d} \sim \mathcal N(\mu, 1)$. $R_{m}$ grows with $m$, toward chance. Blocks used together add their evidence, so their Bayes risk falls below every $R_{m}$, and {func}`prolearn.datasets.block_parity_bayes_risk` computes it. An agent that finds only the blocks up to some size does no better than those blocks' Bayes risk together. Finding a block of size $m$ means searching among $\binom{D_{x}}{m}$ sets of coordinates, so larger blocks are harder to find.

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

- **`block-parity`** takes blocks of sizes 2 to 9, $D_{x} = 51$ and $\mu = 2$, with one sample per step for $T = 500$ steps and a horizon of $T_{\mathrm{h}} = 200$ steps. No experiment runs it. {doc}`The example </auto_examples/plot_make_block_parity>` draws the figure.
