# Hierarchical Markov

```{image} /auto_examples/images/sphx_glr_plot_make_hierarchical_markov_001.svg
:alt: The quadrants each of three tasks labels, and one stream's quadrants against time as the tasks switch
```

Scenario 3 of De Silva et al. (NeurIPS 2024, arXiv 2411.00109), as their code draws it. Each sample's two coordinates place it in one of four quadrants. Going around the square, quadrants $q = 0, 1, 2, 3$ have the signs $(-, +)$, $(-, -)$, $(+, -)$ and $(+, +)$. Task $k$ gives quadrant $k$ the label 0 and the next quadrant the label 1.

Tasks switch in blocks of $T_{\mathrm{p}} \in \mathbb Z_{>0}$ steps, with $T_{\mathrm{p}}$ even. The first half of a block starts on task 0. At each step it may jump to task 2, when $j_{t} = 1$, and then it stays there. The second half holds task 1. At step $t \in \lbrace 1, \ldots, T \rbrace$, with $k(1) = 0$:

$$
\begin{array}{ll}
j_{t} \sim \mathrm{Bernoulli}(0.2) & \in \lbrace 0, 1 \rbrace \\
k(t) = \left\lbrace \begin{array}{ll} 1 & \text{if } (t - 1) \bmod T_{\mathrm{p}} \ge T_{\mathrm{p}} / 2 \\ 2 & \text{else if } j_{t} = 1 \text{ or } k(t - 1) = 2 \\ 0 & \text{otherwise} \end{array} \right. & \in \lbrace 0, 1, 2 \rbrace \\
y_{t} \sim \mathrm{Bernoulli}(1/2) & \in \lbrace 0, 1 \rbrace \\
q_{t} = (k(t) + y_{t}) \bmod 4 & \in \lbrace 0, 1, 2, 3 \rbrace \\
\lvert x_{t,1} \rvert, \lvert x_{t,2} \rvert \sim \mathrm{Uniform}[1, 2], \text{ with the signs of quadrant } q_{t} & x_{t} \in \mathbb R^{2}
\end{array}
$$

The quadrant and the step's place in its block fix the label, so the Bayes risk is 0. Without the step, the quadrants in the middle of the cycle hold both labels. {func}`prolearn.datasets.make_hierarchical_markov` draws the stream.

- **`hierarchical-markov`** takes $T_{\mathrm{p}} = 20$ and $T = 500$, with one sample per step.

Each run is scored every 50 steps from step 0. Prospective risk weighs a horizon of $T_{\mathrm{h}} = 200$ steps. Its arms are Pro-MLP and MLP. {doc}`The example </auto_examples/plot_make_hierarchical_markov>` draws the figure, with three samples per step.
