# A task that flips periodically

The input is $x_{t} \sim \mathcal{U}([-2, -1] \cup [1, 2])$. The label is $y_{t} = \mathbf{1}\lbrace x_{t} > 0 \rbrace$ in the first block of 20 steps and its opposite in the next, alternating every 20 steps, drawn by {func}`prolearn.datasets.make_periodic`. This is the synthetic setting of Fig. 2 in De Silva et al. (NeurIPS 2024). The Bayes risk is 0, from the sign of $x_{t}$ and the block's parity. The time features include $\omega_{20} = \pi / 20$, whose period of 40 steps is that of the label rule.

A learner that ignores time has prospective risk 0.5, chance. Its prediction is the same at every future step, and the window of $H = 200$ future steps spans 5 full cycles: half its steps follow each rule. So its expected prospective risk is 0.5 at every step, not an oscillation. Each checkpoint is scored on one continuation of 200 steps, so the measured risk scatters around 0.5.

![Left: the label each task gives each input interval. Right: the active task at each step, above prospective risk over time](figures/periodic-risk.svg)

Task A labels $x \in [1, 2]$ as 1 and $x \in [-2, -1]$ as 0. Task B flips both labels. The strip above the risk panel marks the active task: A for steps 1 to 20, B for steps 21 to 40, and so on.

MLP and OMLP stay between 0.41 and 0.56, and average 0.50 at step 1200. Pro-MLP stays between 0.33 and 0.59 until step 700. It then falls within 50 to 150 steps, at a step that differs by seed. At step 750 its risks are 0.10, 0.49 and 0.18. At step 800 they are 0.08, 0.07 and 0.55. It is at most 0.01 from step 850, and 0.00 on all 3 seeds at step 1200. Pro-OMLP starts falling near step 600, is at 0.13, 0.18 and 0.28 at step 750, and ends at 0.05, 0.04 and 0.10 at step 1200. Its step size never falls below 0.01, so it keeps adapting, and with 8 samples per step it settles above Pro-MLP.

![Prospective risk against cumulative training FLOPs](figures/periodic-flops.svg)

By step 1200, Pro-MLP has spent 6.9 billion training FLOPs and Pro-OMLP 125 million, about 55 times fewer. Their risks are 0.00 and 0.06.

At step 1200, Pro-MLP's prospective risk is below MLP's by 0.50 on average, and Pro-OMLP's below OMLP's by 0.44, in all 3 seeds.
