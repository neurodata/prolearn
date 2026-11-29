# Alternating binary labels

The input is constant, $x_{t} = 1$. The label is $y_{t} \sim \mathrm{Bernoulli}(0.2)$ at odd steps and $\mathrm{Bernoulli}(0.8)$ at even steps, drawn by {func}`prolearn.datasets.make_bernoulli` with `alternating=True`. This is Scenario 2 of Fig. 1 in De Silva et al. (NeurIPS 2024). The Bayes risk is 0.2, from predicting 0 at odd steps and 1 at even steps. A learner that ignores time can do no better than chance, 0.5. With time features it can match the Bayes rule: the first harmonic frequency, $\omega_{1} = \pi$, gives $\cos \pi t = (-1)^{t}$, the step's parity.

![Prospective and instantaneous risk over time](figures/alternating-bernoulli-risk.svg)

At $t = 0$ every learner is at chance, 0.50. MLP and OMLP stay there. Pro-MLP falls steadily: 0.40 at step 6, 0.39 at step 19, 0.30 at step 62 and 0.23 at step 200, where its 95% interval is 0.004. Pro-OMLP reaches 0.41 at step 19, 0.26 at step 62 and 0.28 at step 200, with an interval of 0.010. Its step size never falls below 0.01, so it keeps adapting, and with 8 samples per step it settles above Pro-MLP.

![Prospective risk against cumulative training FLOPs](figures/alternating-bernoulli-flops.svg)

By step 200, Pro-MLP has spent 138 million training FLOPs and Pro-OMLP 21 million, about 7 times fewer, for 0.23 against 0.28.

![Per-seed difference in prospective risk, each prospective learner minus its learner without time](figures/alternating-bernoulli-paired.svg)

At step 200, Pro-MLP's prospective risk is below MLP's by 0.27 on average, in all 100 seeds. Pro-OMLP's is below OMLP's by 0.22, in all 100 seeds.
