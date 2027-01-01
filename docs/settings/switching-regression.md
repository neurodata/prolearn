# Switching regression

```{image} /auto_examples/images/sphx_glr_plot_make_periodic_regression_001.svg
:alt: Targets against time, with the targets of positive and negative inputs trading places every 10 steps, each centered on a line at its true mean
```

This is {doc}`switching <switching>` with a real-valued target. Two tasks take turns and see the same inputs, and task 1 flips the sign of task 0's slope. At step $t \in \lbrace 1, \ldots, T \rbrace$:

$$
\begin{array}{ll}
x_{t} \sim \mathrm{Uniform}\left([-2, -1] \cup [1, 2]\right) & \in \mathbb R \\
k(t) = \lfloor (t - 1) / T_{\mathrm{p}} \rfloor \bmod 2 & \in \lbrace 0, 1 \rbrace \\
\epsilon_{t} \sim \mathcal N(0, \sigma^{2}) & \in \mathbb R \\
y_{t} = (-1)^{k(t)} \beta x_{t} + \epsilon_{t} & \in \mathbb R
\end{array}
$$

where $T_{\mathrm{p}} \in \mathbb Z_{>0}$ is the number of steps between switches, $\beta \in \mathbb R$ is the slope, and $\sigma \in \mathbb R_{\ge 0}$ is the standard deviation of the noise.

In the figure, circles are filled where $x_{t} > 0$. The lines are the true mean targets of positive and negative inputs, $\pm 1.5 \, (-1)^{k(t)} \beta$, since $|x_{t}|$ has mean 1.5. Circles spread around their line because $x_{t}$ varies, and by the noise.

**The levels.** The score is the {ref}`prospective squared error <evals-regression>`. An agent that knows the slope at every step leaves only the noise, so the Bayes risk is $\sigma^{2}$. Averaged over both tasks, the slopes cancel, and the best prediction that ignores time is 0. Its risk is the variance of $y_{t}$, $\beta^{2} \, \mathbb E[x_{t}^{2}] + \sigma^{2}$ with $\mathbb E[x_{t}^{2}] = 7/3$. That is the chance level.

**`periodic-regression`** takes $\beta = 0.6514$ and $\sigma = 0.1$, so the chance level is 1 and the Bayes risk is 0.01. At variance 1, the target needs no scaling. The rest matches `periodic-single`: $T_{\mathrm{p}} = 10$, $T = 500$, one sample per step, and a horizon of $T_{\mathrm{h}} = 200$ steps.

{func}`prolearn.datasets.make_periodic_regression` draws the stream, and {doc}`the example </auto_examples/plot_make_periodic_regression>` draws the figure.
