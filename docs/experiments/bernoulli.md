# IID binary labels

The input is constant, $x_{t} = 1$, and the label is $y_{t} \sim \mathrm{Bernoulli}(0.2)$ at every step, drawn by {func}`prolearn.datasets.make_bernoulli`. This is Scenario 1 of Fig. 1 in De Silva et al. (NeurIPS 2024). The future looks like the past, so time cannot help. The Bayes risk is 0.2, from always predicting 0. Chance is 0.5, a uniform guess over the two labels.

![Prospective and instantaneous risk over time](figures/bernoulli-risk.svg)

Before any data, at $t = 0$, each untrained learner predicts mostly one label, so each seed's risk is near 0.2 or 0.8. The mean over 100 seeds is 0.51 for the prospective learners and 0.54 for the others, at chance within its 95% interval of about $\pm 0.05$. After one sample, most seeds drew label 0 and learned to predict it, and the mean falls to 0.27.

Three learners then sit near the Bayes risk: MLP at 0.20 by step 20, and OMLP and Pro-OMLP at 0.21 to 0.22. Pro-MLP does not. Its mean is 0.35 at step 5, 0.38 at step 10 and 0.36 at step 20. Each refit trains to a plateau on few samples, with 50 time features, so it can fit noise in the labels to the steps where they fell, and the steps ahead inherit that noise. The curves fit that account, but this experiment does not separate it from effects of optimization or initialization.

![Prospective risk against cumulative training FLOPs](figures/bernoulli-flops.svg)

By step 20, MLP and Pro-MLP, refitting at 9 steps, have spent 9 to 39 million training FLOPs. OMLP and Pro-OMLP, updating at every step, have spent 0.9 to 1.7 million.

![Per-seed difference in prospective risk, each prospective learner minus its learner without time](figures/bernoulli-paired.svg)

At step 20, Pro-MLP's prospective risk is above MLP's in all 100 seeds, by 0.16 on average. Pro-OMLP's is above OMLP's by 0.01 on average: higher in 32 seeds, lower in 2, and equal in the rest. Time carries no information here, so neither learner gains from it.
