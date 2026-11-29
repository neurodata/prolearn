# IID binary labels

The input is constant, $x_t = 1$, and the label is $y_t \sim \mathrm{Bernoulli}(0.2)$ at every step, drawn by {func}`prolearn.datasets.make_bernoulli`. This is Scenario 1 of Fig. 1 in De Silva et al. (NeurIPS 2024). The future looks like the past, so time cannot help. The Bayes risk is 0.2, from always predicting 0. Chance is 0.5, a uniform guess over the two labels.

![Prospective and instantaneous risk over time](figures/bernoulli-risk.svg)

Before any data, at $t = 0$, each untrained learner predicts mostly one label, so each seed's risk is near 0.2 or 0.8. The mean over 100 seeds is 0.51 with time features and 0.54 without, at chance within its 95% interval of about $\pm 0.05$. After one sample, most seeds drew label 0 and learned to predict it, and the mean falls to 0.27.

Three learners then sit near the Bayes risk: MLP - time at 0.20 by step 20, and O-MLP $\pm$ time at 0.21 to 0.22. MLP + time does not. Its mean is 0.35 at step 5, 0.38 at step 10 and 0.36 at step 20. Each refit trains to a plateau on few samples, with 50 time features, so it can fit noise in the labels to the steps where they fell, and the steps ahead inherit that noise. The curves fit that account, but this experiment does not separate it from effects of optimization or initialization.

![Prospective risk against cumulative training FLOPs](figures/bernoulli-flops.svg)

By step 20 the MLPs, refitting at 9 steps, have spent 9 to 39 million training FLOPs. The O-MLPs, updating at every step, have spent 0.9 to 1.7 million.

![Per-seed difference in prospective risk, + time minus - time](figures/bernoulli-paired.svg)

For the MLP, time features raise prospective risk at step 20 in all 100 seeds, by 0.16 on average. For the O-MLP they raise it by 0.01 on average: in 32 seeds it is higher, in 2 lower, and in the rest equal. Time carries no information here, so neither learner gains from it.
