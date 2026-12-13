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

The two sides overlap. The boundary never returns, and the labels flip every $P$ steps, so a learner has to track both. The Bayes rule predicts $\mathbf{1}\lbrace x_{t} < \epsilon t \rbrace \oplus k(t)$, and its risk is $\Phi(-\mu)$ at every step. {func}`prolearn.datasets.make_periodic_drift` draws the stream.

```{image} /auto_examples/images/sphx_glr_plot_make_periodic_drift_001.svg
:alt: Inputs against time beside a rising boundary, with the labels flipping every 10 steps
```

- **`periodic-drift`** takes $\epsilon = 0.4$, $P = 10$ and $\mu = 2$, with 20 samples per step for $T = 500$ steps. Its Bayes risk is 2.275%.

Prospective risk weighs a horizon of $H = 50$ steps. Its arms are Pro-MLP with Fourier features, with monomials, and with both. The arms with monomials skip the checkpoint at step 0. {doc}`The example </auto_examples/plot_make_periodic_drift>` draws the figure, with $\epsilon = 0.1$.
