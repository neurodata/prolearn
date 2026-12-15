# Drift

Two classes sit on either side of a boundary $\epsilon t$ that rises at a constant rate $\epsilon$, so the rule that maps an input to its label changes at every step and never repeats. A fair coin $c_{t}$ picks the class, and each class fills a unit interval 10 above or below the boundary:

$$
\begin{array}{l}
c_{t} \sim \mathrm{Bernoulli}(1/2) \\
x_{t} \mid c_{t} = 0 \sim \mathrm{Uniform}[\epsilon t + 10, \epsilon t + 11] \\
x_{t} \mid c_{t} = 1 \sim \mathrm{Uniform}[\epsilon t - 11, \epsilon t - 10] \\
y_{t} = \mathbf{1}\{x_{t} < \epsilon t\}
\end{array}
$$

The symbols:

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $T \in \mathbb Z_{>0}$, $t \in \lbrace 1, \ldots, T\rbrace$ | the number of steps, and the step |
| $\epsilon \in \mathbb R$ | the boundary's rise per step |
| $c_{t} \in \lbrace 0, 1\rbrace$ | the coin that picks the class |
| $x_{t} \in \mathbb R$, $y_{t} \in \lbrace 0, 1\rbrace$ | input and label at step $t$ |
| $\mathbf 1\lbrace \cdot \rbrace \in \lbrace 0, 1\rbrace$ | 1 when its condition holds, else 0 |
| $H \in \mathbb Z_{>0}$ | the horizon, in steps |
```

The Bayes risk is 0. {func}`prolearn.datasets.make_linear_drift` draws the stream.

```{image} /auto_examples/images/sphx_glr_plot_make_linear_drift_001.svg
:alt: Inputs against time, with both classes rising beside a dashed boundary
```

Both settings take $\epsilon = 0.4$ and $T = 500$:

- **`linear-drift-steep`** holds 20 samples per step.
- **`linear-drift-steep-single`** holds one sample per step.

Prospective risk weighs a horizon of $H = 50$ steps, over which the boundary moves the whole gap between the classes. A boundary fitted midway between the classes at a checkpoint misplaces the lower class in the second half of the horizon. Its risk is a reference line on the drift figures. Tracking the drift without reading time does not beat it. Polynomial time features fit a window to the steps seen, so those arms skip the checkpoint at step 0. {doc}`The example </auto_examples/plot_make_linear_drift>` draws the figure, with $\epsilon = 0.1$.
