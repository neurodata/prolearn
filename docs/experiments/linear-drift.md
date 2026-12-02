# A boundary that drifts linearly

At step $t$, each sample's $x$ is uniform on $[\varepsilon t + 10, \varepsilon t + 11]$ or on $[\varepsilon t - 11, \varepsilon t - 10]$, chosen by a fair coin. The label is $y = \mathbf{1}\lbrace x < \varepsilon t \rbrace$, with $\varepsilon = 0.1$. {func}`prolearn.datasets.make_linear_drift` draws it, and $x$ is not rescaled. Each step holds 20 samples. The Bayes risk is 0, from the sign of $x - \varepsilon t$, and chance is 0.5.

The two classes sit 20 apart, and the boundary moves 0.1 per step. A boundary fitted at step $t$ stays correct for about 100 steps. Past that, the class at $\varepsilon t + 10$ has moved over where the other class once was. A learner that fits every sample since step 0 sees the classes overlap in $x$ once the stream is longer than 200 steps.

**Evaluation.** As on [the Experiments index](index.md), with three changes. Each run lasts $T = 500$ steps, the horizon is $H = 50$, and checkpoints fall every 25 steps from $t = 0$. Each seed draws one stream of 550 steps. The setting runs 3 seeds.

**Learners.** MLP, OMLP, Pro-MLP and Pro-OMLP are those of [the Experiments index](index.md), with the same settings. Four more batch arms read polynomial time features, {class}`prolearn.preprocessing.PolynomialTimeFeatures`, of degree 4 and no constant. Each maps $t$ to $\tilde t = 2(t - a)/(b - a) - 1$, from a window $(a, b)$, then reads $P_1(\tilde t), \ldots, P_4(\tilde t)$. They train as Pro-MLP does.

| Name | Features |
| --- | --- |
| Pro-MLP (mono) | Monomials, $P_k(\tilde t) = \tilde t^k$, on the fixed window $(0, T + H) = (0, 550)$ |
| Pro-MLP (Legendre) | Legendre polynomials on the same fixed window |
| Pro-MLP (mono, fit) | Monomials on a window refitted at each checkpoint to the first and last training step. It has no window at $t = 0$, so it skips that checkpoint |
| Pro-MLP (mono, fit + H) | Monomials on a window refitted at each checkpoint from the first training step to $H$ steps past the last. It uses $H$ but not $T$. It skips $t = 0$ too |

RoPE-TF, the batch Transformer of [the Experiments index](index.md) with rotary steps, is a baseline. Its rotary steps give relative position without a trend feature. It runs on the CPU, with torch on 4 threads.

A batch learner has no instantaneous risk at its first checkpoint, since it has not fitted yet. The result file records it as null.

![Prospective risk over time, for the arms with time features or rotary steps](figures/linear-drift-risk.svg)

OMLP has prospective risk 0 at every checkpoint after step 0, on every seed. It needs no time features here. It updates on its latest 8 samples, and the boundary moves only 5 over the horizon of 50 steps, a quarter of the gap between the classes. So this setting, at $H = 50$, does not separate a learner that tracks the drift from one that forecasts it.

The arms without time, MLP and OMLP, have their own figures, of [risk over time](figures/linear-drift-risk-no-time.svg) and of [risk against training FLOPs](figures/linear-drift-flops-no-time.svg), not shown here.

MLP falls to 0 by step 50, then climbs as old samples come to overlap new ones. Its 3 seeds are at 0.44, 0.49 and 0.41 at step 200, and at 0.50 at step 500. Pro-MLP, with harmonic features, climbs more slowly. Its seeds are at 0.26, 0.35 and 0.29 at step 200, and at 0.50, 0.49 and 0.50 at step 500. Periodic features cannot extend a linear trend past the data. Pro-OMLP stays lower but drifts up late. Its seeds end at 0.19, 0.20 and 0.13 at step 500.

The two arms with a fixed window stay near 0. From step 100 on, Pro-MLP (mono) has mean risk 0.009, 0.020 and 0.015 across its 3 seeds, and Pro-MLP (Legendre) 0.021, 0.034 and 0.018. Each seed of either arm exceeds 0.05 at 1 to 4 of those 17 checkpoints. From step 250 on, Pro-MLP (mono) is at 0 on every seed, except seed 1 at 0.07 at step 275. Pro-MLP (Legendre) has seed 1 at 0.27 at step 500.

Pro-MLP (mono, fit) is less stable. Its seeds have mean risk 0.065, 0.039 and 0.115 from step 100 on, and exceed 0.05 at 6, 5 and 11 of the 17 checkpoints. Its window ends at the last training step, so each forecast evaluates the polynomials at $\tilde t$ from 1 to about $1 + 2H/t$, outside the range the MLP trained on. A fixed window that covers $T + H$ keeps every forecast inside it.

The fixed window uses $T$, the run's length, which a learner running indefinitely would not know. Pro-MLP (mono, fit + H) needs only the steps it has seen and $H$, and its window still covers every step it forecasts. It matches the fixed-window arms. Its seeds have mean risk 0.008, 0.023 and 0.009 from step 100 on, and exceed 0.05 at 1, 4 and 2 of the 17 checkpoints, with a highest risk of 0.13. So the fixed window's edge over the fitted one does not need $T$.

RoPE-TF is at 0 on every seed from step 25 to step 75. It climbs from step 100 to 300, at about the time MLP does, but not steadily. Its seeds are at 0.40, 0.29 and 0.36 at step 200, and at 0.50, 0.50 and 0.47 at step 275. Seed 1 is at 0 at step 250, and seeds 1 and 2 are at 0 at step 300. From step 325 on, every seed stays below 0.02, and all end at 0 at step 500. These runs do not show why it recovers.

![Prospective risk against cumulative training FLOPs, for the arms with time features or rotary steps](figures/linear-drift-flops.svg)

By step 500, OMLP has spent 0.80 to 1.1 billion training FLOPs across seeds, and Pro-OMLP 2.3 to 2.4 billion. The batch arms refit from new weights at each checkpoint and spend more. MLP has spent 13 to 21 billion, Pro-MLP (mono, fit) 29 to 31 billion, Pro-MLP (mono, fit + H) 29 to 42 billion, Pro-MLP (Legendre) 42 to 57 billion, Pro-MLP (mono) 48 to 64 billion, and Pro-MLP 86 to 167 billion. RoPE-TF has spent 7.9 to 8.4 trillion, about 50 times Pro-MLP's most, including scoring its held-out samples for early stopping. All are measured.
