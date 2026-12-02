# A boundary that drifts past the gap

At step $t$, each sample's $x$ is uniform on $[\varepsilon t + 10, \varepsilon t + 11]$ or on $[\varepsilon t - 11, \varepsilon t - 10]$, chosen by a fair coin. The label is $y = \mathbf{1}\lbrace x < \varepsilon t \rbrace$, with $\varepsilon = 0.4$. {func}`prolearn.datasets.make_linear_drift` draws it, and $x$ is not rescaled. Each step holds 20 samples. The Bayes risk is 0, from the sign of $x - \varepsilon t$, and chance is 0.5.

Over the horizon of $H = 50$ steps, the boundary moves $\varepsilon H = 20$, the whole gap between the classes. A boundary fitted midway between the classes at step $t$ misplaces the lower class from about step $t + 26$ on, when its samples land above it. Such a boundary has risk near 0.24 over the horizon. So tracking the drift without reading time is not enough here.

**Why this slope.** At $\varepsilon = 0.1$, the boundary moves only 5 over the horizon, a quarter of the gap. There OMLP, which reads no time, has prospective risk 0 at every checkpoint after step 0, on every seed. It updates on its latest 8 samples, so it tracks the drift without forecasting it. That slope does not separate a learner that tracks the drift from one that forecasts it. Its runs are summarized [at the end of this page](#at-a-slope-of-0-1).

**Evaluation.** As on [the Experiments index](index.md), with three changes. Each run lasts $T = 500$ steps, the horizon is $H = 50$, and checkpoints fall every 25 steps from $t = 0$. Each seed draws one stream of 550 steps. The setting runs 3 seeds. Pro-OMLP (mono, fit + H) ran after the checkpoints changed to every $T/10$ steps, so its checkpoints fall every 50 steps, from $t = 50$. The trees, online Transformers and GRUs ran after the change too. Their checkpoints fall every 50 steps from $t = 0$, so 8 fall from step 150 on.

**Learners.** MLP, OMLP, Pro-MLP and Pro-OMLP are those of [the Experiments index](index.md), with the same settings. Pro-MLP and Pro-OMLP read its 50 harmonic (Fourier) features, so this page calls them Pro-MLP (Fourier) and Pro-OMLP (Fourier). Three more batch arms read polynomial time features, {class}`prolearn.preprocessing.PolynomialTimeFeatures`, of degree 4 and no constant. Each maps $t$ to $\tilde t = 2(t - a)/(b - a) - 1$, from a window $(a, b)$, then reads $P_1(\tilde t), \ldots, P_4(\tilde t)$. They train as Pro-MLP does.

| Name | Features |
| --- | --- |
| Pro-MLP (Legendre) | Legendre polynomials on the fixed window $(0, T + H) = (0, 550)$ |
| Pro-MLP (mono, fit + H) | Monomials, $P_k(\tilde t) = \tilde t^k$, on a window refitted at each checkpoint from the first training step to $H$ steps past the last. It uses $H$ but not $T$. It has no window at $t = 0$, so it skips that checkpoint |
| Pro-MLP (Legendre, fit + H) | Legendre polynomials on the same refitted window as Pro-MLP (mono, fit + H). It skips $t = 0$ too |
| Pro-OMLP (mono, fit + H) | The online MLP of OMLP, with the features of Pro-MLP (mono, fit + H). Its window is refitted at every step, from the first step seen to $H$ steps past the latest. Each update recomputes the features of its 8 buffered samples under the current window. It skips $t = 0$ |

RoPE-TF, the batch Transformer of [the Experiments index](index.md) with rotary steps, is a baseline. Its rotary steps give relative position without a trend feature. It runs on the CPU, with torch on 4 threads.

The trees and the online Transformers are those of [the Experiments index](index.md), with the same settings: Forest, Pro-Forest, OForest, Pro-OForest, OTF, Pro-OTF and RoPE-OTF. Their Pro- arms read its harmonic features. GRU and OGRU are its batch and online GRUs. Each reads its latest 64 samples in order, and each query's offset from the latest of them, but no step. A head embeds each offset from 1 to $H$.

The GRUs ran on JHU's Skipjack cluster, on 4 cores of an Intel Xeon Gold 6248R. Every other arm ran on an Apple M4. The result file records the M4 alone, so the GRUs' times do not compare with the other arms'. Their FLOPs and risks do.

A batch learner has no instantaneous risk at its first checkpoint, since it has not fitted yet. The result file records it as null.

![Prospective risk over time, for the arms with time features that forecast the drift, against OMLP](figures/linear-drift-steep-risk.svg)

![Prospective risk over time, for the arms with time features that fail to forecast the drift, against OMLP](figures/linear-drift-steep-risk-fails.svg)

The same arms have figures of risk against training FLOPs, [for the arms that work](figures/linear-drift-steep-flops.svg) and [for the arms that fail](figures/linear-drift-steep-flops-fails.svg). The arms without time, MLP, OMLP, Forest, OForest, OTF, GRU and OGRU, have figures of [risk over time](figures/linear-drift-steep-risk-no-time.svg) and of [risk against training FLOPs](figures/linear-drift-steep-flops-no-time.svg). Pro-MLP (Legendre), on its fixed window, is left out of the figures. Its runs stay in the result file.

**Results.** Means below are over the checkpoints from step 150 on, per seed.

The Fourier features fail. Pro-MLP (Fourier) sits at chance, with means of 0.50, 0.49 and 0.51. MLP is also at chance, with 0.48, 0.50 and 0.45. Pro-OMLP (Fourier) scores 0.38, 0.35 and 0.32. That is worse than OMLP, which scores 0.25, 0.26 and 0.26, close to the 0.24 of a boundary fitted midway.

Pro-MLP (mono, fit + H) stays near 0. Its means are 0.048, 0.019 and 0.076. It exceeds 0.05 at 5, 2 and 6 of 15 checkpoints, and its highest risk is 0.28. Pro-MLP (Legendre) scores 0.24, 0.26 and 0.23, no better than OMLP. It exceeds 0.05 at 13 or 14 of 15 checkpoints. Pro-MLP (Legendre, fit + H) scores 0.32, 0.27 and 0.25, also no better than OMLP. It exceeds 0.05 at 14, 14 and 12 of 15 checkpoints.

The two fit + H arms read polynomials on the same window. The MLP's first layer is linear in its inputs and has a bias. So with either basis, it can form any polynomial of degree 4 or less in $\tilde t$, and the gap between the two arms comes from training, not from what the features can express. These runs do not show which part of training causes it.

Pro-OMLP (mono, fit + H) separates the features from batch training. It stays near 0 too. Its means are 0.008, 0.009 and 0.017, over 8 checkpoints from step 150 on. It exceeds 0.05 at 1 of 8 checkpoints on each seed, and its highest risk is 0.14. It reaches 0 by step 200 on every seed. OMLP, the same learner without time features, scores 0.25, 0.26 and 0.26. So at this slope, on these 3 seeds, the monomials on the fit + H window, not batch training, carry Pro-MLP (mono, fit + H)'s gain over OMLP. Its checkpoints are half as dense as the other arms', so its means average fewer readings.

RoPE-TF scores 0.20, 0.20 and 0.13. It exceeds 0.05 at 7, 10 and 5 of 15 checkpoints, and reaches 0.50 at least once on every seed. Its risk swings between 0 and about 0.5, chance, from checkpoint to checkpoint. These runs do not show why.

The trees and the online Transformers fail too. Pro-Forest, Forest and Pro-OForest sit at chance, with means between 0.49 and 0.50 on every seed. OForest scores 0.47 on every seed. OTF scores 0.26, 0.29 and 0.26, close to OMLP. Pro-OTF does worse than OTF, with 0.38, 0.43 and 0.35. RoPE-OTF scores 0.36, 0.17 and 0.15. Each of these arms exceeds 0.05 at 7 or 8 of its 8 checkpoints on every seed.

GRU has risk 0 at every checkpoint from step 100 on, on every seed. OGRU scores 0.45 on every seed. GRU reads no step, so it is the only arm without time features that forecasts the drift. Its means are below those of Pro-MLP (mono, fit + H) and Pro-OMLP (mono, fit + H) on every seed. These runs do not show how it forecasts. One account fits them. The drift is the same at every step, and the head embeds each query's offset from the context. So training on pairs up to $H$ steps apart can teach where the boundary sits at each offset.

**Cost.** At $t = 500$ the cumulative training FLOPs per run were: OMLP about 1 billion, Pro-OMLP (Fourier) about 2 billion, MLP 13 to 21 billion, Pro-MLP (Fourier) 53 to 69 billion. The polynomial arms used: Pro-MLP (mono, fit + H) 24 to 51 billion, Pro-MLP (Legendre) 70 to 77 billion, Pro-MLP (Legendre, fit + H) 54 to 102 billion. Pro-OMLP (mono, fit + H) used about 1.1 billion, as OMLP does. RoPE-TF used 8.6 to 11.6 trillion. Forest used about 0.32 billion, OForest about 0.35 billion, Pro-OForest about 1.7 billion and Pro-Forest about 9 billion. OGRU used about 0.45 trillion, the online Transformers about 1.5 trillion each and GRU about 7.1 trillion.

By $t = 500$ each run had trained for: OForest 6 to 7 s, Pro-OForest 14 to 19 s, Forest 69 to 79 s, Pro-Forest 91 to 100 s, and the online Transformers 125 to 161 s, on the M4. On Skipjack, OGRU trained for about 168 s and GRU for 4,268 to 4,631 s.

## At a slope of 0.1

The same arms ran at $\varepsilon = 0.1$, with the same evaluation. Their runs are in `docs/experiments/results/linear-drift.json`, from `experiments/run_periodic.py linear-drift`. Means below are over the 17 checkpoints from step 100 on, per seed.

OMLP has risk 0 at every checkpoint after step 0. MLP falls to 0 by step 50, then climbs as old samples come to overlap new ones. A learner that fits every sample since step 0 sees the classes overlap in $x$ once the stream is longer than 200 steps. MLP is at 0.50 at step 500 on every seed. Pro-MLP (Fourier) climbs more slowly but also ends near 0.50, since periodic features cannot extend a linear trend past the data. Pro-OMLP (Fourier) stays lower but drifts up late, and ends at 0.19, 0.20 and 0.13.

Two of the three polynomial arms stay near 0. Pro-MLP (Legendre), on its fixed window, has means of 0.021, 0.034 and 0.018. Pro-MLP (mono, fit + H) has 0.008, 0.023 and 0.009, and a highest risk of 0.13. Its window needs only the steps seen and $H$, not $T$. Pro-MLP (Legendre, fit + H) does not stay near 0. Its means are 0.12, 0.18 and 0.13, and it exceeds 0.05 at 13, 15 and 16 of the 17 checkpoints.

RoPE-TF is at 0 on every seed from step 25 to step 75. It climbs from step 100 to 300, at about the time MLP does, but not steadily. From step 325 on, every seed stays below 0.02, and all end at 0 at step 500. These runs do not show why it recovers. It spent 7.9 to 8.4 trillion training FLOPs by step 500, about 50 times Pro-MLP (Fourier)'s most.

At $\varepsilon = 0.1$, Legendre polynomials on the fixed window and monomials on the fit + H window stay near 0. At $\varepsilon = 0.4$, among the arms with time features, only the monomials on the fit + H window do. The batch GRU, which has no time features, reaches 0 there too. Legendre polynomials on the fit + H window fail at both slopes.
