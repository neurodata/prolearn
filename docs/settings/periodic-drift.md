# Periodic drift

```{image} /auto_examples/images/sphx_glr_plot_make_periodic_drift_001.svg
:alt: Inputs against time beside a rising boundary, with the labels flipping every 10 steps
```

Two classes drift and switch at once. At step $t \in \lbrace 1, \ldots, T \rbrace$, a fair coin picks a side $s_{t}$. The input sits $\mu \in \mathbb R_{>0}$ above or below a boundary that rises $\epsilon \in \mathbb R$ per step, with standard normal noise $\varepsilon_{t}$. The task $k(t)$ switches every $T_{\mathrm{p}} \in \mathbb Z_{>0}$ steps, as in [switching](switching.md), with $\oplus$ addition mod 2:

$$
\begin{array}{ll}
s_{t} \sim \mathrm{Uniform}\lbrace -1, 1 \rbrace & \in \lbrace -1, 1 \rbrace \\
\varepsilon_{t} \sim \mathcal N(0, 1) & \in \mathbb R \\
x_{t} = \epsilon t + \mu s_{t} + \varepsilon_{t} & \in \mathbb R \\
k(t) = \lfloor (t - 1) / T_{\mathrm{p}} \rfloor \bmod 2 & \in \lbrace 0, 1 \rbrace \\
y_{t} = \mathbf{1}\lbrace s_{t} = -1 \rbrace \oplus k(t) & \in \lbrace 0, 1 \rbrace
\end{array}
$$

The two sides overlap. The boundary never returns, and the labels flip every $T_{\mathrm{p}}$ steps, so an agent has to track both. The Bayes rule predicts $\mathbf{1}\lbrace x_{t} < \epsilon t \rbrace \oplus k(t)$, and its risk is $\Phi(-\mu)$ at every step, with $\Phi$ the standard normal distribution function. {func}`prolearn.datasets.make_periodic_drift` draws the stream.

- **`periodic-drift`** takes $\epsilon = 0.4$, $T_{\mathrm{p}} = 10$ and $\mu = 2$, with 20 samples per step for $T = 500$ steps. Its Bayes risk is 2.275%.

Prospective risk weighs a horizon of $T_{\mathrm{h}} = 50$ steps. Its arms are Pro-MLP with Fourier features, with monomials, and with both. The arms with monomials skip the checkpoint at step 0. {doc}`The example </auto_examples/plot_make_periodic_drift>` draws the figure, with $\epsilon = 0.1$.
