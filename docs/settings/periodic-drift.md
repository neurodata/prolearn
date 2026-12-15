# Periodic drift

Two classes drift and switch at once. A fair coin picks a side $s_{t} = \pm 1$, and the input sits $\mu$ above or below a boundary that rises $\epsilon$ per step, with standard normal noise $\varepsilon_{t}$. The task $k(t)$ switches every $P$ steps, as in [switching](switching.md):

$$
\begin{array}{l}
s_{t} \sim \mathrm{Uniform}\{-1, 1\} \\
x_{t} = \epsilon t + \mu s_{t} + \varepsilon_{t}, \quad \varepsilon_{t} \sim N(0, 1) \\
k(t) = \lfloor (t - 1) / P \rfloor \bmod 2 \\
y_{t} = \mathbf{1}\{s_{t} = -1\} \oplus k(t)
\end{array}
$$

The symbols:

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $T \in \mathbb Z_{>0}$, $t \in \lbrace 1, \ldots, T\rbrace$ | the number of steps, and the step |
| $\epsilon \in \mathbb R$ | the boundary's rise per step |
| $\mu \in \mathbb R_{>0}$ | the distance of each side's center from the boundary |
| $s_{t} \in \lbrace -1, 1\rbrace$ | the side, above or below the boundary |
| $\varepsilon_{t} \in \mathbb R$ | noise |
| $x_{t} \in \mathbb R$, $y_{t} \in \lbrace 0, 1\rbrace$ | input and label at step $t$ |
| $P \in \mathbb Z_{>0}$ | the number of steps between switches |
| $k : \mathbb Z_{>0} \to \lbrace 0, 1\rbrace$ | the task at a step |
| $\oplus : \lbrace 0, 1\rbrace^{2} \to \lbrace 0, 1\rbrace$ | addition mod 2 |
| $\mathbf 1\lbrace \cdot \rbrace \in \lbrace 0, 1\rbrace$ | 1 when its condition holds, else 0 |
| $\Phi : \mathbb R \to (0, 1)$ | the standard normal distribution function |
| $H \in \mathbb Z_{>0}$ | the horizon, in steps |
```

The two sides overlap. The boundary never returns, and the labels flip every $P$ steps, so a learner has to track both. The Bayes rule predicts $\mathbf{1}\lbrace x_{t} < \epsilon t \rbrace \oplus k(t)$, and its risk is $\Phi(-\mu)$ at every step. {func}`prolearn.datasets.make_periodic_drift` draws the stream.

```{image} /auto_examples/images/sphx_glr_plot_make_periodic_drift_001.svg
:alt: Inputs against time beside a rising boundary, with the labels flipping every 10 steps
```

- **`periodic-drift`** takes $\epsilon = 0.4$, $P = 10$ and $\mu = 2$, with 20 samples per step for $T = 500$ steps. Its Bayes risk is 2.275%.

Prospective risk weighs a horizon of $H = 50$ steps. Its arms are Pro-MLP with Fourier features, with monomials, and with both. The arms with monomials skip the checkpoint at step 0. {doc}`The example </auto_examples/plot_make_periodic_drift>` draws the figure, with $\epsilon = 0.1$.
