# Periodic drift

Two classes drift and switch at once. A fair coin picks a side $s_{t} = \pm 1$, and the input is $x_{t} = \epsilon t + \mu s_{t} + \varepsilon_{t}$, with $\varepsilon_{t}$ standard normal. So each side is a unit-variance Gaussian $\mu$ above or below a boundary that moves $\epsilon$ per step, and the two overlap. The task $k(t)$ switches every $P$ steps, as in the switching streams. In task 0 the lower side is labeled 1, and in task 1 the upper side. The boundary never returns, and the labels flip every $P$ steps, so a learner has to track both. {func}`prolearn.datasets.make_periodic_drift` draws the stream and defines it exactly.

- **`periodic-drift`** takes $\epsilon = 0.4$, $P = 10$ and $\mu = 2$, with 20 samples per step.

Prospective risk weighs a horizon of $H = 50$ steps. The Bayes rule labels by the side of the boundary and the task, and its risk is $\Phi(-\mu)$, 2.275%, at every step. Its arms are Pro-MLP with Fourier features, with monomials, and with both. The arms with monomials skip the checkpoint at step 0.
