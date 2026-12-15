# Switching

Two tasks take turns, and each sees the same inputs. At step $t \in \lbrace 1, \ldots, T \rbrace$, each sample's input $x_{t}$ is uniform on two separate intervals. The task $k(t) \in \lbrace 0, 1 \rbrace$ switches every $P$ steps, and task 1 flips the label of task 0, with $\oplus$ addition mod 2:

$$
\begin{array}{l}
x_{t} \sim \mathrm{Uniform}\left([-2, -1] \cup [1, 2]\right) \\
k(t) = \lfloor (t - 1) / P \rfloor \bmod 2 \\
y_{t} = \mathbf{1}\{x_{t} > 0\} \oplus k(t)
\end{array}
$$

The symbols:

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $T \in \mathbb Z_{>0}$, $t \in \lbrace 1, \ldots, T\rbrace$ | the number of steps, and the step |
| $x_{t} \in [-2, -1] \cup [1, 2]$, $y_{t} \in \lbrace 0, 1\rbrace$ | input and label at step $t$ |
| $P \in \mathbb Z_{>0}$ | the number of steps between switches |
| $k : \mathbb Z_{>0} \to \lbrace 0, 1\rbrace$ | the task at a step |
| $\oplus : \lbrace 0, 1\rbrace^{2} \to \lbrace 0, 1\rbrace$ | addition mod 2 |
| $\mathbf 1\lbrace \cdot \rbrace \in \lbrace 0, 1\rbrace$ | 1 when its condition holds, else 0 |
| $H \in \mathbb Z_{>0}$ | the horizon, in steps |
```

The label depends on the input and the step, so the Bayes risk is 0, and a learner that ignores time is right half the time. {func}`prolearn.datasets.make_periodic` draws the stream. It is the setting of Fig. 2 in Bai et al. (AGI 2025, arXiv 2507.07965).

```{image} /auto_examples/images/sphx_glr_plot_make_periodic_001.svg
:alt: Inputs against time, with the labels of the two classes trading places every 10 steps
```

Both settings take $P = 10$ and $T = 500$:

- **`periodic-single`** holds one sample per step.
- **`periodic-poisson`** holds a Poisson number of samples per step, with mean 1, so some steps hold none.

Prospective risk weighs a horizon of $H = 200$ steps. {doc}`The example </auto_examples/plot_make_periodic>` draws the figure.
