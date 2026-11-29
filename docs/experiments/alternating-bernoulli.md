# Alternating binary labels

The input is constant, $x_{t} = 1$. The label is $y_{t} \sim \mathrm{Bernoulli}(0.2)$ at odd steps and $\mathrm{Bernoulli}(0.8)$ at even steps, drawn by {func}`prolearn.datasets.make_bernoulli` with `alternating=True`. This is Scenario 2 of Fig. 1 in De Silva et al. (NeurIPS 2024). The Bayes risk is 0.2, from predicting 0 at odd steps and 1 at even steps. A learner that ignores time can do no better than chance, 0.5. With time features it can match the Bayes rule: the first harmonic frequency, $\omega_{1} = \pi$, gives $\cos \pi t = (-1)^{t}$, the step's parity.

![Prospective and instantaneous risk over time](figures/alternating-bernoulli-risk.svg)

At $t = 0$ every learner is at chance, 0.50. MLP and OMLP stay there. Pro-MLP reaches 0.45 at step 5, 0.38 at step 10 and 0.38 at step 20. Pro-OMLP reaches 0.49 at step 5, 0.45 at step 10 and 0.28 at step 20. Neither reaches the Bayes risk of 0.2 in 20 steps. Pro-MLP's early stopping chooses its epochs on the latest fifth of the steps, 1 to 4 steps here. With so few, it often stops before the parity is learned.

![Prospective risk against cumulative training FLOPs](figures/alternating-bernoulli-flops.svg)

By step 20, Pro-OMLP has spent 1.7 million training FLOPs and Pro-MLP 31 million, about 18 times more, for 0.28 against 0.38.

![Per-seed difference in prospective risk, each prospective learner minus its learner without time](figures/alternating-bernoulli-paired.svg)

At step 20, Pro-MLP's prospective risk is below MLP's by 0.12 on average: lower in 77 seeds and higher in 12. Pro-OMLP's is below OMLP's by 0.22: lower in 98 seeds and higher in 1.
