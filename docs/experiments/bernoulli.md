# IID binary labels

The input is constant, $x_{t} = 1$, and the label is $y_{t} \sim \mathrm{Bernoulli}(0.2)$ at every step, drawn by {func}`prolearn.datasets.make_bernoulli`. This is Scenario 1 of Fig. 1 in De Silva et al. (NeurIPS 2024). The future looks like the past, so time cannot help. The Bayes risk is 0.2, from always predicting 0. Chance is 0.5, a uniform guess over the two labels.

![Prospective and instantaneous risk over time](figures/bernoulli-risk.svg)

Before any data, at $t = 0$, each untrained learner predicts mostly one label, so each seed's risk is near 0.2 or 0.8. The mean over 100 seeds is 0.51 for the prospective learners and 0.54 for the others, at chance within its 95% interval of about 0.05. After one sample the mean is 0.27 for every learner.

MLP reaches the Bayes risk by step 20, at 0.20, and OMLP and Pro-OMLP sit at 0.21 to 0.22. Pro-MLP lags them: 0.28 at step 5, 0.26 at step 10 and 0.23 at step 20. Its early stopping holds out the latest fifth of the steps, which is 1 to 4 steps here, so it chooses its epochs on very few samples.

![Prospective risk against cumulative training FLOPs](figures/bernoulli-flops.svg)

By step 20, training has cost 30 million FLOPs for Pro-MLP, 8 million for MLP, 1.7 million for Pro-OMLP and 0.9 million for OMLP. The batch learners refit at 9 steps, and each refit also searches for its epoch count.

![Per-seed difference in prospective risk, each prospective learner minus its learner without time](figures/bernoulli-paired.svg)

At step 20, Pro-MLP's prospective risk is above MLP's by 0.03 on average: higher in 33 seeds and lower in none. Pro-OMLP's is above OMLP's by 0.01 on average: higher in 32 seeds and lower in 2. Time carries no information here, so neither learner gains from it, and the batch learner pays more for it.
