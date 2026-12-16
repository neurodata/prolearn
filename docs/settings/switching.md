# Switching

```{image} /auto_examples/images/sphx_glr_plot_make_periodic_001.svg
:alt: Inputs against time, with the labels of the two classes trading places every 10 steps
```

Two tasks take turns, and each sees the same inputs. At step $t \in \lbrace 1, \ldots, T \rbrace$, each sample's input $x_{t}$ is uniform on two separate intervals. The task $k(t)$ switches every $T_{\mathrm{p}} \in \mathbb Z_{>0}$ steps, and task 1 flips the label of task 0, with $\oplus$ addition mod 2:

$$
\begin{array}{ll}
x_{t} \sim \mathrm{Uniform}\left([-2, -1] \cup [1, 2]\right) & \in \mathbb R \\
k(t) = \lfloor (t - 1) / T_{\mathrm{p}} \rfloor \bmod 2 & \in \lbrace 0, 1 \rbrace \\
y_{t} = \mathbf{1}\lbrace x_{t} > 0 \rbrace \oplus k(t) & \in \lbrace 0, 1 \rbrace
\end{array}
$$

The label depends on the input and the step, so the Bayes risk is 0, and an agent that ignores time is right half the time. {func}`prolearn.datasets.make_periodic` draws the stream. It is the setting of Fig. 2 in Bai et al. (AGI 2025, arXiv 2507.07965).

Both settings take $T_{\mathrm{p}} = 10$ and $T = 500$:

- **`periodic-single`** holds one sample per step.
- **`periodic-poisson`** holds a Poisson number of samples per step, with mean 1, so some steps hold none.

Prospective risk weighs a horizon of $T_{\mathrm{h}} = 200$ steps. {doc}`The example </auto_examples/plot_make_periodic>` draws the figure.
