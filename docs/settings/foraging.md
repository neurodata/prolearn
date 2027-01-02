# Foraging

```{image} /auto_examples/images/sphx_glr_plot_foraging_001.svg
:alt: A row of seven cells with the agent on patch A, above the reward of patches A and B against time. They take turns of 10 steps, and the reward shrinks within each
```

An agent moves along a row of cells, and food appears in two of them in turn. Its actions change what it sees next. This is the foraging task of [Bai et al. (2026)](https://proceedings.mlr.press/v331/bai26a.html). At step $s$ the agent is at position $x_{s}$ and takes action $a_{s}$:

$$
\begin{array}{ll}
x_{1} = 1, \quad x_{s+1} = \min(\max(x_{s} + a_{s}, 0), 6) & \in \lbrace 0, \ldots, 6 \rbrace \\
a_{s} & \in \lbrace -1, 0, 1 \rbrace \\
k(s) = \lfloor (s - 1) / 10 \rfloor \bmod 2 & \in \lbrace 0, 1 \rbrace \\
y_{s} = -10 \cdot 0.6^{(s - 1) \bmod 10} \, \mathbf 1 \lbrace x_{s} = c_{k(s)} \rbrace & \in \mathbb R
\end{array}
$$

where $c_{0} = 1$ and $c_{1} = 5$ are the patches, $k(s)$ is the patch that pays at step $s$, and $y_{s}$ is the cost, the negative reward. Moves are deterministic. The code numbers the actions 0, 1 and 2.

**The best policy** leaves a patch before its turn ends, so that it reaches the other one as that starts to pay. An agent that sees only its position can do no better than stay on one patch.

```{image} /auto_examples/images/sphx_glr_plot_foraging_002.svg
:alt: The best policy's patch against time. It moves between the two patches, and arrives as each starts to pay
```

(prospective-regret)=
**The score.** At a checkpoint $t$, the agent's policy $\pi_{t}$ runs on from $x_{t}$ without learning. Its prospective regret is how much more it costs per step than the best policy from there, with no discount:

$$
\frac{1}{T_{\mathrm h}} \left( \mathbb E_{\pi_{t}} \left[ \sum_{\Delta=1}^{T_{\mathrm h}} y_{t+\Delta} \right] - \min_{\pi} \mathbb E_{\pi} \left[ \sum_{\Delta=1}^{T_{\mathrm h}} y_{t+\Delta} \right] \right) \in [0, \infty)
$$

with $T_{\mathrm h} = 100$ steps. Both terms are exact: the best policy's cost is found by dynamic programming, and a random policy's by following the probability of each cell.

**The levels.** Averaged over every cell and phase, the best policy earns 2.40 reward per step. Moving at random has regret 2.04. The best policy that sees only the position goes to the nearer patch and stays, with regret 1.16. An agent that sees only its position cannot do better, though one that remembers recent rewards could.

**The run** lasts $T = 1000$ steps, scored every 50. An agent moves at random for the first 200. It first fits at step 200, then at every step before it acts.

**Use it.** {class}`prolearn.environments.Foraging` is the task. {func}`prolearn.control.control_over_time` runs any agent with two methods, `fit(positions, actions, costs)` and `policy(x, t)`, and returns its prospective regret at each checkpoint. {class}`prolearn.control.Agent` defines both.
