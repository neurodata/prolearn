# A boundary that drifts past the gap

At step $t$, each sample's $x$ is uniform on $[\varepsilon t + 10, \varepsilon t + 11]$ or on $[\varepsilon t - 11, \varepsilon t - 10]$, chosen by a fair coin. The label is $y = \mathbf{1}\lbrace x < \varepsilon t \rbrace$, with $\varepsilon = 0.4$. {func}`prolearn.datasets.make_linear_drift` draws it, and $x$ is not rescaled. Each step holds 20 samples. The Bayes risk is 0, from the sign of $x - \varepsilon t$, and chance is 0.5.

Over the horizon of $H = 50$ steps, the boundary moves $\varepsilon H = 20$, the whole gap between the classes. A boundary fitted midway between the classes at step $t$ misplaces the lower class from about step $t + 26$ on, when its samples land above it. Such a boundary has risk near 0.24 over the horizon. So tracking the drift without reading time is not enough here.

**Why this slope.** At $\varepsilon = 0.1$, the boundary moves only 5 over the horizon, a quarter of the gap. There OMLP, which reads no time, has prospective risk 0 at every checkpoint after step 0, on every seed. It updates on its latest 8 samples, so it tracks the drift without forecasting it. That slope does not separate a learner that tracks the drift from one that forecasts it. Its runs are summarized [at the end of this page](#at-a-slope-of-0-1).

**Evaluation.** As on [the Experiments index](index.md), with three changes. Each run lasts $T = 500$ steps, the horizon is $H = 50$, and checkpoints fall every 25 steps from $t = 0$. Each seed draws one stream of 550 steps. The setting runs 3 seeds.

**Learners.** MLP, OMLP, Pro-MLP and Pro-OMLP are those of [the Experiments index](index.md), with the same settings. Pro-MLP and Pro-OMLP read its 50 harmonic (Fourier) features. Four more batch arms read polynomial time features, {class}`prolearn.preprocessing.PolynomialTimeFeatures`, of degree 4 and no constant. Each maps $t$ to $\tilde t = 2(t - a)/(b - a) - 1$, from a window $(a, b)$, then reads $P_1(\tilde t), \ldots, P_4(\tilde t)$. They train as Pro-MLP does.

| Name | Features |
| --- | --- |
| Pro-MLP (mono) | Monomials, $P_k(\tilde t) = \tilde t^k$, on the fixed window $(0, T + H) = (0, 550)$ |
| Pro-MLP (Legendre) | Legendre polynomials on the same fixed window |
| Pro-MLP (mono, fit) | Monomials on a window refitted at each checkpoint to the first and last training step. It has no window at $t = 0$, so it skips that checkpoint |
| Pro-MLP (mono, fit + H) | Monomials on a window refitted at each checkpoint from the first training step to $H$ steps past the last. It uses $H$ but not $T$. It skips $t = 0$ too |

RoPE-TF, the batch Transformer of [the Experiments index](index.md) with rotary steps, is a baseline. Its rotary steps give relative position without a trend feature. It runs on the CPU, with torch on 4 threads.

A batch learner has no instantaneous risk at its first checkpoint, since it has not fitted yet. The result file records it as null.

![Prospective risk over time, for the arms with time features](figures/linear-drift-steep-risk.svg)

![Prospective risk against cumulative training FLOPs, for the arms with time features](figures/linear-drift-steep-flops.svg)

The arms without time, MLP and OMLP, have their own figures, of [risk over time](figures/linear-drift-steep-risk-no-time.svg) and of [risk against training FLOPs](figures/linear-drift-steep-flops-no-time.svg), not shown here.

**Results.** Means below are over the checkpoints from step 150 on, per seed.

The harmonic features fail. Pro-MLP sits at chance, with means of 0.50, 0.49 and 0.51. MLP is also at chance, with 0.48, 0.50 and 0.45. Pro-OMLP scores 0.38, 0.35 and 0.32. That is worse than OMLP, which scores 0.25, 0.26 and 0.26, close to the 0.24 of a boundary fitted midway.

Three polynomial arms have a lower mean than OMLP on every seed, but only one stays near 0. Pro-MLP (mono, fit + H) has means of 0.048, 0.019 and 0.076. It exceeds 0.05 at 5, 2 and 6 of 15 checkpoints, and its highest risk is 0.28. Pro-MLP (mono) scores 0.19, 0.09 and 0.12, with risks up to 0.51. Pro-MLP (mono, fit) scores 0.17, 0.19 and 0.14.

Pro-MLP (Legendre) scores 0.24, 0.26 and 0.23, no better than OMLP. It exceeds 0.05 at 13 or 14 of 15 checkpoints. Its features span the same polynomials as Pro-MLP (mono), on the same window. So the gap between the two arms comes from training, not from what the features can express. Which part of training causes it, these runs do not show.

**Cost.** At $t = 500$ the cumulative training FLOPs per run were: OMLP about 1 billion, Pro-OMLP about 2 billion, MLP 13 to 21 billion, Pro-MLP 53 to 69 billion. The polynomial arms used: Pro-MLP (mono, fit + H) 24 to 51 billion, Pro-MLP (mono, fit) 29 to 34 billion, Pro-MLP (mono) 40 to 72 billion, Pro-MLP (Legendre) 70 to 77 billion.

## At a slope of 0.1

The same arms ran at $\varepsilon = 0.1$, with the same evaluation. Their runs are in `docs/experiments/results/linear-drift.json`, from `experiments/run_periodic.py linear-drift`. Means below are over the 17 checkpoints from step 100 on, per seed.

OMLP has risk 0 at every checkpoint after step 0. MLP falls to 0 by step 50, then climbs as old samples come to overlap new ones. A learner that fits every sample since step 0 sees the classes overlap in $x$ once the stream is longer than 200 steps. MLP is at 0.50 at step 500 on every seed. Pro-MLP climbs more slowly but also ends near 0.50, since periodic features cannot extend a linear trend past the data. Pro-OMLP stays lower but drifts up late, and ends at 0.19, 0.20 and 0.13.

The two arms with a fixed window stay near 0. Pro-MLP (mono) has means of 0.009, 0.020 and 0.015, and Pro-MLP (Legendre) 0.021, 0.034 and 0.018. Pro-MLP (mono, fit) is less stable, with 0.065, 0.039 and 0.115. Its window ends at the last training step, so each forecast evaluates the polynomials at $\tilde t$ from 1 to about $1 + 2H/t$, outside the range the MLP trained on. Pro-MLP (mono, fit + H) matches the fixed-window arms, with 0.008, 0.023 and 0.009, and a highest risk of 0.13. So the fixed window's edge over the fitted one does not need $T$.

RoPE-TF is at 0 on every seed from step 25 to step 75. It climbs from step 100 to 300, at about the time MLP does, but not steadily. From step 325 on, every seed stays below 0.02, and all end at 0 at step 500. These runs do not show why it recovers. It spent 7.9 to 8.4 trillion training FLOPs by step 500, about 50 times Pro-MLP's most.

At $\varepsilon = 0.1$, the fixed windows and the fit + H window all stay near 0, and the fitted window is less stable. At $\varepsilon = 0.4$, only the fit + H window stays near 0.
