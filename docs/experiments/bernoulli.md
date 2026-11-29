# IID binary labels

The input is constant, $x_{t} = 1$, and the label is $y_{t} \sim \mathrm{Bernoulli}(0.2)$ at every step, drawn by {func}`prolearn.datasets.make_bernoulli`. This is Scenario 1 of Fig. 1 in De Silva et al. (NeurIPS 2024). The future looks like the past, so time cannot help. The Bayes risk is 0.2, from always predicting 0. Chance is 0.5, a uniform guess over the two labels.

![Prospective and instantaneous risk over time](figures/bernoulli-risk.svg)

Before any data, at $t = 0$, each untrained learner predicts mostly one label, so each seed's risk is near 0.2 or 0.8. The mean over 100 seeds is 0.51 for the prospective learners and 0.54 for the others, at chance within its 95% interval of about 0.05. After one sample the mean is 0.27 for every learner.

The batch learners settle at the Bayes risk. MLP reaches 0.20 by step 19. Pro-MLP reaches 0.24 at step 19 and 0.21 at step 200, where its 95% interval is 0.004. The online learners do not settle. Each step trains them on only the latest 8 samples, so a seed's risk moves from step to step. At step 200, OMLP is at 0.22 and Pro-OMLP at 0.30, with intervals near 0.02.

![Prospective risk against cumulative training FLOPs](figures/bernoulli-flops.svg)

By step 200, training has cost 112 million FLOPs for Pro-MLP, 51 million for MLP, 21 million for Pro-OMLP and 11 million for OMLP.

![Per-seed difference in prospective risk, each prospective learner minus its learner without time](figures/bernoulli-paired.svg)

At step 200, Pro-MLP's prospective risk is above MLP's by 0.006 on average, higher in 11 seeds and lower in none. Pro-OMLP's is above OMLP's by 0.07, higher in 93 seeds and lower in 4. Time carries no information here, so neither learner gains from it. The online learner, which sees only its latest samples, pays more for it.
