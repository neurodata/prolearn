# Foraging

```{image} /auto_examples/images/sphx_glr_plot_foraging_001.svg
:alt: A row of seven cells with the agent on patch A. Below it, on one time axis, the reward of patches A and B, which take turns of 10 steps, and the best policy's cell, which reaches each patch as it starts to pay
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

**The best policy** leaves a patch before its turn ends, so that it reaches the other one as that starts to pay. The gaps in its line are the three steps it spends between them. An agent that sees only its position can do no better than stay on one patch.

(prospective-loss)=
**The score.** At a checkpoint $t$, the agent's policy $\pi_{t}$ runs on from $x_{t}$ without learning. Its prospective loss is the mean cost per step that it will pay, with no discount:

$$
\ell_{t}(\pi_{t}) = \frac{1}{T_{\mathrm h}} \, \mathbb E_{\pi_{t}} \left[ \sum_{\Delta=1}^{T_{\mathrm h}} y_{t+\Delta} \right] \in [-10, 0]
$$

with $T_{\mathrm h} = 100$ steps. Lower is better. It is exact, since it follows the probability of each cell. It needs no best policy, which most tasks do not know.

**The levels.** Here the best policy is known, by dynamic programming. Averaged over every cell and phase, the losses are:

| Policy | Prospective loss | Prospective regret |
| --- | --- | --- |
| Best policy | −2.40 | 0 |
| Best policy that sees only the position | −1.24 | 1.16 |
| Random moves | −0.36 | 2.04 |

The best policy that sees only the position goes to the nearer patch and stays. An agent that remembers recent rewards could do better without a clock.

(prospective-regret)=
**Regret.** The prospective regret is the loss minus the least possible from the same cell and step, $\ell_{t}(\pi_{t}) - \min_{\pi} \ell_{t}(\pi)$. The least possible loss depends on where the agent is at the checkpoint, from −2.44 to −2.22 over the cells and phases, so the loss varies a little for that reason alone, and the regret does not.

**The run** lasts $T = 1000$ steps, scored every 50. An agent moves at random for the first 200. It first fits at step 200, then at every step before it acts.

**Use it.** {class}`prolearn.environments.Foraging` is the task. {func}`prolearn.control.control_over_time` runs any agent with two methods, `fit(positions, actions, costs)` and `policy(x, t)`, and returns its prospective loss at each checkpoint, and its regret. {class}`prolearn.control.Agent` defines both.
