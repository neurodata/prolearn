# A boundary that drifts past the gap

The setting is [the linear drift](linear-drift.md) with a steeper slope, $\varepsilon = 0.4$. At step $t$, each sample's $x$ is uniform on $[\varepsilon t + 10, \varepsilon t + 11]$ or on $[\varepsilon t - 11, \varepsilon t - 10]$, chosen by a fair coin. The label is $y = \mathbf{1}\lbrace x < \varepsilon t \rbrace$. Each step holds 20 samples. The Bayes risk is 0, and chance is 0.5.

Over the horizon of $H = 50$ steps, the boundary moves $\varepsilon H = 20$, the whole gap between the classes. A boundary fitted midway between the classes at step $t$ misplaces the lower class from about step $t + 26$ on, when its samples land above it. Such a boundary has risk near 0.24 over the horizon. So tracking the drift without reading time is not enough here, while on the slope of 0.1 OMLP scored 0.

**Evaluation and learners.** As on [the linear drift](linear-drift.md): $T = 500$, $H = 50$, checkpoints every 25 steps from $t = 0$, and 3 seeds. The same eight arms run with the same settings. Pro-MLP and Pro-OMLP read the 50 harmonic (Fourier) features of [the Experiments index](index.md). The four polynomial arms read monomials or Legendre polynomials of degree 4, on the windows that page describes.

![Prospective risk over time, for the arms with time features](figures/linear-drift-steep-risk.svg)

![Prospective risk against cumulative training FLOPs, for the arms with time features](figures/linear-drift-steep-flops.svg)

The arms without time, MLP and OMLP, have their own figures, of [risk over time](figures/linear-drift-steep-risk-no-time.svg) and of [risk against training FLOPs](figures/linear-drift-steep-flops-no-time.svg), not shown here.

**Results.** Means below are over the checkpoints from step 150 on, per seed.

The harmonic features fail. Pro-MLP sits at chance, with means of 0.50, 0.49 and 0.51. MLP is also at chance, with 0.48, 0.50 and 0.45. Pro-OMLP scores 0.38, 0.35 and 0.32. That is worse than OMLP, which scores 0.25, 0.26 and 0.26, close to the 0.24 of a boundary fitted midway.

Three polynomial arms have a lower mean than OMLP on every seed, but only one stays near 0. Pro-MLP (mono, fit + H) has means of 0.048, 0.019 and 0.076. It exceeds 0.05 at 5, 2 and 6 of 15 checkpoints, and its highest risk is 0.28. Pro-MLP (mono) scores 0.19, 0.09 and 0.12, with risks up to 0.51. Pro-MLP (mono, fit) scores 0.17, 0.19 and 0.14.

Pro-MLP (Legendre) scores 0.24, 0.26 and 0.23, no better than OMLP. It exceeds 0.05 at 13 or 14 of 15 checkpoints. Its features span the same polynomials as Pro-MLP (mono), on the same window. So the gap between the two arms comes from training, not from what the features can express. Which part of training causes it, these runs do not show.

On the slope of 0.1, the fixed windows and the fit + H window all stayed near 0, and the fitted window was less stable. At this slope, only the fit + H window stays near 0.

**Cost.** At $t = 500$ the cumulative training FLOPs per run were: OMLP about 1 billion, Pro-OMLP about 2 billion, MLP 13 to 21 billion, Pro-MLP 53 to 69 billion. The polynomial arms used: Pro-MLP (mono, fit + H) 24 to 51 billion, Pro-MLP (mono, fit) 29 to 34 billion, Pro-MLP (mono) 40 to 72 billion, Pro-MLP (Legendre) 70 to 77 billion.
