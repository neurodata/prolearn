# A task that flips periodically

The input is $x_{t} \sim \mathcal{U}([-2, -1] \cup [1, 2])$. The label is $y_{t} = \mathbf{1}\lbrace x_{t} > 0 \rbrace$ in the first block of 20 steps and its opposite in the next, alternating every 20 steps, drawn by {func}`prolearn.datasets.make_periodic`. This is the synthetic setting of Fig. 2 in De Silva et al. (NeurIPS 2024). The Bayes risk is 0, from the sign of $x_{t}$ and the block's parity. The time features include $\omega_{20} = \pi / 20$, whose period of 40 steps is that of the label rule.

A learner that ignores time has prospective risk 0.5, chance. Its prediction is the same at every future step, and the window of $H = 200$ future steps spans 5 full cycles: half its steps follow each rule. So its expected prospective risk is 0.5 at every step, not an oscillation.

![Left: the label each task gives each input interval. Right: the active task at each step, above prospective risk over time](figures/periodic-risk.svg)

Task A labels $x \in [1, 2]$ as 1 and $x \in [-2, -1]$ as 0. Task B flips both labels. The strip above the risk panel marks the active task: A for steps 1 to 20, B for steps 21 to 40, and so on.

MLP and OMLP stay between 0.49 and 0.51. Pro-MLP stays between 0.29 and 0.55 until step 700. It then falls within 50 to 150 steps, at a step that differs by seed. At step 750 its risks are 0.08, 0.49 and 0.16. At step 800 they are 0.08, 0.05 and 0.50. It is at most 0.01 from step 850, and 0.00 on all 3 seeds at step 1200. Pro-OMLP stays between 0.32 and 0.53 through step 500, then falls on all 3 seeds together. Its risks are 0.15, 0.19 and 0.22 at step 600, and 0.05, 0.10 and 0.09 at step 650. It ends at 0.01 on all 3 seeds at step 1200, just above Pro-MLP's 0.00.

GBT stays between 0.49 and 0.51. Pro-GBT stays between 0.49 and 0.51 through step 50, since a leaf holds at least 20 samples and so no tree splits below 40. It first falls below 0.1 at step 200, 500 and 150 on the 3 seeds, while Pro-MLP stays at 0.29 or above until step 700. Pro-GBT does not settle there: from step 500 its risk reaches 0.07, 0.23 and 0.09 on the 3 seeds. It ends at 0.01, 0.04 and 0.01 at step 1200, above Pro-MLP's 0.00.

ARF stays between 0.49 and 0.51. Pro-ARF falls slowly and does not settle. It is between 0.20 and 0.30 on all 3 seeds by step 500, and ends at 0.17, 0.24 and 0.20 at step 1200. Between steps 500 and 1200 its risk rises as high as 0.31, 0.33 and 0.36 on the 3 seeds. Its trees split a leaf only after 50 samples, each split considers about 7 of the 51 features, and a tree whose errors drift is replaced. Which of these keeps it above the other prospective learners is not tested here.

TF and OTF stay between 0.49 and 0.51. No Transformer trains until it holds more than 64 samples: a full context and a query. Pro-TF first falls below 0.1 at step 300, 300 and 350 on the 3 seeds. After step 400 it stays at or below 0.09, and it ends at 0.004, 0.002 and 0.008 at step 1200. Pro-OTF first falls below 0.1 at step 300, 350 and 300. After step 400 it stays below 0.13, and it ends at 0.02, 0.01 and 0.04. Pro-GBT falls below 0.1 first on 2 of the 3 seeds, and Pro-TF on the third.

![Prospective risk against cumulative training FLOPs](figures/periodic-flops.svg)

By step 1200, Pro-MLP has spent 6.9 billion training FLOPs and Pro-OMLP 1.8 billion, about 3.7 times fewer. Pro-OMLP's count includes the search of up to 10 AdaGrad steps before each update. Their risks are 0.00 and 0.01. Pro-GBT has spent 17.5 billion, about 2.5 times Pro-MLP. The trees' FLOPs are estimated from their node counts, and the MLPs' are measured. ARF counts no FLOPs, so the FLOPs figure leaves it out. Its training took 1.0 seconds for Pro-ARF on seed 0, against 34 for Pro-OMLP, 17 for Pro-MLP and 28 for Pro-GBT. Pro-TF has spent 33 to 41 trillion FLOPs across seeds, about 2,100 times Pro-GBT, and Pro-OTF 3.4 trillion, about 190 times. Their training took 990 to 2,900 seconds and 120 to 130 seconds, with the runs sharing one machine's cores.

At step 1200, Pro-MLP's prospective risk is below MLP's by 0.50 on average, Pro-OMLP's below OMLP's by 0.49, Pro-GBT's below GBT's by 0.48, Pro-ARF's below ARF's by 0.29, Pro-TF's below TF's by 0.50, and Pro-OTF's below OTF's by 0.48, in all 3 seeds.
