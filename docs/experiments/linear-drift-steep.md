# Infinitely many tasks

Two classes sit on either side of a boundary that moves up at a constant rate, so the rule that maps an input to its label changes at every step and never repeats. Each class fills a unit interval 10 above or below the boundary, and the boundary moves 0.4 per step. Each step holds 20 samples. {func}`prolearn.datasets.make_linear_drift` draws the stream and defines it exactly.

Over a horizon of 50 steps, the boundary moves the whole gap between the classes. A boundary fitted midway between the classes at a checkpoint misplaces the lower class about halfway through the horizon, so its risk is near 0.24. Tracking the drift without reading time does not beat that.

**Evaluation.** Each run lasts $T = 500$ steps and is scored every 25 steps from step 0. At each checkpoint, prospective risk averages $K = 100$ futures of $H = 50$ steps, with uniform weights over the steps. Each seed draws one stream of 550 steps, shared by every learner. The setting runs 3 seeds. Pro-OMLP (monomial) and the trees ran after the checkpoints changed to every $T/10$ steps, so their checkpoints fall every 50 steps. Pro-OMLP (monomial) and Pro-Forest (monomial) start at $t = 50$, Pro-MLP (monomial) and Pro-MLP (Legendre) at $t = 25$, and the others at $t = 0$.

**Learners.** This page draws the MLPs and the trees of [the Algorithms index](../algorithms/index.md): MLP and OMLP without time, Pro-MLP (Fourier) and Pro-OMLP (Fourier) with harmonic features, Pro-MLP (monomial), Pro-OMLP (monomial) and Pro-MLP (Legendre) with polynomial features, and Forest, OForest, Pro-Forest and Pro-OForest. The Transformers and GRUs, including Pro-TF (monomial) and the small Transformers, are on [the context learners page](context-learners.md). The forecasters read one value per step, and this setting has 20, so they do not run.

![Prospective risk over time, for the arms that end significantly below chance](figures/linear-drift-steep-risk.svg)

_**Figure 1.** Monomials on a window that reaches $H$ steps ahead forecast the drift and stay near the Bayes risk. Legendre polynomials on the same window reach it only at the last checkpoint. OMLP and Pro-OMLP (Fourier) track the drift without forecasting it, near the 0.24 of a boundary fitted midway. Prospective risk, the median over seeds in bold, with the interquartile range shaded. O marks an online learner. Dotted: chance. Dashed: Bayes risk. Bands above 0.6 are cut off at the top._

![Prospective risk over time, for the arms that do not end significantly below chance](figures/linear-drift-steep-risk-fails.svg)

_**Figure 2.** MLP, Pro-MLP (Fourier) and the four trees stay at chance. Lines as in Figure 1. Bands above 0.6 are cut off at the top._

The same arms have figures of risk against training FLOPs, [for the arms below chance](figures/linear-drift-steep-flops.svg) and [for the rest](figures/linear-drift-steep-flops-fails.svg).

**Results.** The Fourier features do not forecast the drift. Pro-MLP (Fourier) sits at chance with MLP. Pro-OMLP (Fourier) does worse than OMLP, which tracks the drift near the risk of a boundary fitted midway.

Monomials do forecast it. Pro-MLP (monomial) stays near the Bayes risk, with occasional spikes. Pro-MLP (Legendre) does no better than OMLP until the last checkpoint.

Pro-MLP (monomial) and Pro-MLP (Legendre) read polynomials on the same window. The MLP's first layer is linear in its inputs and has a bias. So with either basis, it can form any polynomial of degree 4 or less in $\tilde t$, and the gap between the two arms comes from training, not from what the features can express. These runs do not show which part of training causes it.

Pro-OMLP (monomial) separates the features from batch training. It stays near the Bayes risk too, closer than its batch counterpart, while OMLP, the same learner without time features, does not. So at this slope, on these 3 seeds, the monomials, not batch training, carry the gain over OMLP. Its checkpoints are half as dense as the other arms'.

The harmonic features do not help the trees either. Pro-Forest and Pro-OForest sit at chance with Forest and OForest.

**Cost.** The online MLPs spend the fewest training FLOPs, and Pro-OMLP (monomial) costs no more than OMLP. The batch MLPs' curves sit one to two orders of magnitude to their right.
