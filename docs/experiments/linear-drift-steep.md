# Infinitely many tasks

At step $t$, each sample's $x$ is uniform on $[\varepsilon t + 10, \varepsilon t + 11]$ or on $[\varepsilon t - 11, \varepsilon t - 10]$, chosen by a fair coin. The label is $y = \mathbf{1}\lbrace x < \varepsilon t \rbrace$, with $\varepsilon = 0.4$. {func}`prolearn.datasets.make_linear_drift` draws it, and $x$ is not rescaled. Each step holds 20 samples. The Bayes risk is 0, from the sign of $x - \varepsilon t$, and chance is 0.5.

Over the horizon of $H = 50$ steps, the boundary moves $\varepsilon H = 20$, the whole gap between the classes. A boundary fitted midway between the classes at step $t$ misplaces the lower class from about step $t + 26$ on, when its samples land above it. Such a boundary has risk near 0.24 over the horizon. So tracking the drift without reading time is not enough here.

**Evaluation.** Each run lasts $T = 500$ steps and is scored every 25 steps from step 0. At each checkpoint, prospective risk averages $K = 100$ futures of $H = 50$ steps, with uniform weights over the steps. Each seed draws one stream of 550 steps, shared by every learner. The setting runs 3 seeds. Pro-OMLP (monomial), TF and Pro-TF (monomial) ran after the checkpoints changed to every $T/10$ steps, so their checkpoints fall every 50 steps. TF's start at $t = 0$, the others' at $t = 50$.

**Learners.** The arms are those of [the Algorithms index](../algorithms/index.md): MLP and OMLP without time, Pro-MLP (Fourier) and Pro-OMLP (Fourier) with harmonic features, Pro-MLP (monomial), Pro-OMLP (monomial), Pro-MLP (Legendre) and Pro-TF (monomial) with polynomial features, and TF and RoPE-TF as baselines.

![Prospective risk over time, for the arms that end significantly below chance](figures/linear-drift-steep-risk.svg)

_**Figure 1.** Monomials on a window that reaches $H$ steps ahead forecast the drift and stay near the Bayes risk. Legendre polynomials on the same window reach it only at the last checkpoint. Pro-TF (monomial), the Transformer with monomials, reaches it at the end too, from higher risk than Pro-MLP (monomial). OMLP and Pro-OMLP (Fourier) track the drift without forecasting it, near the 0.24 of a boundary fitted midway. Prospective risk, the mean of 3 seeds in bold and each seed thin. O marks an online learner. Dotted: chance. Dashed: Bayes risk._

![Prospective risk over time, for the arms that do not end significantly below chance](figures/linear-drift-steep-risk-fails.svg)

_**Figure 2.** MLP and Pro-MLP (Fourier) stay at chance, TF tracks the drift no better than OMLP, and RoPE-TF swings between 0 and chance. Lines as in Figure 1. Single seeds above 0.6 are cut off at the top._

The same arms have figures of risk against training FLOPs, [for the arms below chance](figures/linear-drift-steep-flops.svg) and [for the rest](figures/linear-drift-steep-flops-fails.svg).

**Results.** The Fourier features do not forecast the drift. Pro-MLP (Fourier) sits at chance with MLP. Pro-OMLP (Fourier) does worse than OMLP, which tracks the drift near the risk of a boundary fitted midway.

Monomials do forecast it. Pro-MLP (monomial) stays near the Bayes risk, with occasional spikes. Pro-MLP (Legendre) does no better than OMLP until the last checkpoint.

Pro-MLP (monomial) and Pro-MLP (Legendre) read polynomials on the same window. The MLP's first layer is linear in its inputs and has a bias. So with either basis, it can form any polynomial of degree 4 or less in $\tilde t$, and the gap between the two arms comes from training, not from what the features can express. These runs do not show which part of training causes it.

Pro-OMLP (monomial) separates the features from batch training. It stays near the Bayes risk too, closer than its batch counterpart, while OMLP, the same learner without time features, does not. So at this slope, on these 3 seeds, the monomials, not batch training, carry the gain over OMLP. Its checkpoints are half as dense as the other arms'.

RoPE-TF swings between the Bayes risk and chance from checkpoint to checkpoint. These runs do not show why.

The monomials help the Transformer too, but less than the MLPs. Pro-TF (monomial) stays below TF and ends at the Bayes risk, but sits above Pro-MLP (monomial) along the way. TF, without time, does no better than OMLP. These runs do not show whether the Transformer's context, its training or its sparser checkpoints cause the gap to Pro-MLP (monomial).

**Cost.** The online MLPs spend the fewest training FLOPs, and Pro-OMLP (monomial) costs no more than OMLP. The batch MLPs spend 10 to 100 times more, and the Transformers hundreds of times more again.

**Devices.** TF and Pro-TF (monomial) also ran one seed on the GPU, through Metal. Those runs are in `docs/experiments/devices/linear-drift-steep-metal.json` and are not drawn. With one seed on Metal, they do not show whether the device shifts risk. Metal trained in about half the CPU's time.
