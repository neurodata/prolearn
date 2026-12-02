# Infinitely many tasks

At step $t$, each sample's $x$ is uniform on $[\varepsilon t + 10, \varepsilon t + 11]$ or on $[\varepsilon t - 11, \varepsilon t - 10]$, chosen by a fair coin. The label is $y = \mathbf{1}\lbrace x < \varepsilon t \rbrace$, with $\varepsilon = 0.4$. {func}`prolearn.datasets.make_linear_drift` draws it, and $x$ is not rescaled. Each step holds 20 samples. The Bayes risk is 0, from the sign of $x - \varepsilon t$, and chance is 0.5.

Over the horizon of $H = 50$ steps, the boundary moves $\varepsilon H = 20$, the whole gap between the classes. A boundary fitted midway between the classes at step $t$ misplaces the lower class from about step $t + 26$ on, when its samples land above it. Such a boundary has risk near 0.24 over the horizon. So tracking the drift without reading time is not enough here.

**Evaluation.** Each run lasts $T = 500$ steps and is scored every 25 steps from step 0. At each checkpoint, prospective risk averages $K = 100$ futures of $H = 50$ steps, with uniform weights over the steps. Each seed draws one stream of 550 steps, shared by every learner. The setting runs 3 seeds. Pro-OMLP (mono, fit + H) ran after the checkpoints changed to every $T/10$ steps, so its checkpoints fall every 50 steps, from $t = 50$.

**Learners.** MLP, OMLP, Pro-MLP and Pro-OMLP are those of [the Algorithms index](../algorithms/index.md), with the same settings. Pro-MLP and Pro-OMLP read its 50 harmonic (Fourier) features, so this page calls them Pro-MLP (Fourier) and Pro-OMLP (Fourier). Three more batch arms read polynomial time features, {class}`prolearn.preprocessing.PolynomialTimeFeatures`, of degree 4 and no constant. Each maps $t$ to $\tilde t = 2(t - a)/(b - a) - 1$, from a window $(a, b)$, then reads $P_1(\tilde t), \ldots, P_4(\tilde t)$. They train as Pro-MLP does.

| Name | Features |
| --- | --- |
| Pro-MLP (Legendre) | Legendre polynomials on the fixed window $(0, T + H) = (0, 550)$ |
| Pro-MLP (mono, fit + H) | Monomials, $P_k(\tilde t) = \tilde t^k$, on a window refitted at each checkpoint from the first training step to $H$ steps past the last. It uses $H$ but not $T$. It has no window at $t = 0$, so it skips that checkpoint |
| Pro-MLP (Legendre, fit + H) | Legendre polynomials on the same refitted window as Pro-MLP (mono, fit + H). It skips $t = 0$ too |
| Pro-OMLP (mono, fit + H) | The online MLP of OMLP, with the features of Pro-MLP (mono, fit + H). Its window is refitted at every step, from the first step seen to $H$ steps past the latest. Each update recomputes the features of its 8 buffered samples under the current window. It skips $t = 0$ |

RoPE-TF, the batch Transformer of [the Algorithms index](../algorithms/index.md) with rotary steps, is a baseline. Its rotary steps give relative position without a trend feature. It runs on the CPU, with torch on 4 threads.

A batch learner has no instantaneous risk at its first checkpoint, since it has not fitted yet. The result file records it as null.

![Prospective risk over time, for the arms that end significantly below chance](figures/linear-drift-steep-risk.svg)

_**Figure 1.** Monomials on a window that reaches $H$ steps ahead forecast the drift and stay near the Bayes risk. Legendre polynomials on the same window reach it only at the last checkpoint. OMLP and Pro-OMLP (Fourier) track the drift without forecasting it, near the 0.24 of a boundary fitted midway. Prospective risk, the mean of 3 seeds in bold and each seed thin. O marks an online learner. Dotted: chance. Dashed: Bayes risk._

![Prospective risk over time, for the arms that do not end significantly below chance](figures/linear-drift-steep-risk-fails.svg)

_**Figure 2.** MLP and Pro-MLP (Fourier) stay at chance, and RoPE-TF swings between 0 and chance. Lines as in Figure 1. Single seeds above 0.6 are cut off at the top._

The same arms have figures of risk against training FLOPs, [for the arms below chance](figures/linear-drift-steep-flops.svg) and [for the rest](figures/linear-drift-steep-flops-fails.svg). Pro-MLP (Legendre), on its fixed window, is left out of the figures. Its runs stay in the result file.

At step 500, Pro-OMLP (mono, fit + H) and Pro-MLP (Legendre, fit + H) are at 0, and Pro-MLP (mono, fit + H) at 0.09. OMLP and Pro-OMLP (Fourier) are at 0.27 and 0.28. MLP and Pro-MLP (Fourier) are at 0.50, and RoPE-TF at 0.32.

**Results.** Means below are over seeds and over the checkpoints from step 150 on.

The Fourier features fail. Pro-MLP (Fourier) sits at chance, at 0.50, and MLP at 0.48. Pro-OMLP (Fourier) scores 0.35. That is worse than OMLP, which scores 0.26, close to the 0.24 of a boundary fitted midway.

Pro-MLP (mono, fit + H) stays near 0, at 0.048. Its mean exceeds 0.05 at 7 of 15 checkpoints, and peaks at 0.10. Pro-MLP (Legendre) scores 0.24 and Pro-MLP (Legendre, fit + H) 0.28, no better than OMLP. Both exceed 0.05 at 14 of 15 checkpoints.

The two fit + H arms read polynomials on the same window. The MLP's first layer is linear in its inputs and has a bias. So with either basis, it can form any polynomial of degree 4 or less in $\tilde t$, and the gap between the two arms comes from training, not from what the features can express. These runs do not show which part of training causes it.

Pro-OMLP (mono, fit + H) separates the features from batch training. It stays near 0 too, at 0.011 over its 8 checkpoints from step 150 on, and peaks at 0.09. OMLP, the same learner without time features, scores 0.26. So at this slope, on these 3 seeds, the monomials on the fit + H window, not batch training, carry Pro-MLP (mono, fit + H)'s gain over OMLP. Its checkpoints are half as dense as the other arms', so its mean averages fewer readings.

RoPE-TF scores 0.18. Its mean exceeds 0.05 at 10 of 15 checkpoints and reaches 0.50. It swings between 0 and chance from checkpoint to checkpoint. These runs do not show why.

**Cost.** By step 500, the mean cumulative training FLOPs were 1.0 billion for OMLP, 1.1 billion for Pro-OMLP (mono, fit + H) and 2.3 billion for Pro-OMLP (Fourier). The batch MLPs spent 18 billion (MLP), 34 billion (Pro-MLP (mono, fit + H)), 59 billion (Pro-MLP (Fourier)), 74 billion (Pro-MLP (Legendre)) and 80 billion (Pro-MLP (Legendre, fit + H)). RoPE-TF spent 10 trillion.
