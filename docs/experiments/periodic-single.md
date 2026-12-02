# A flipping task with one sample per step

The input is $x \sim \mathcal{U}([-2, -1] \cup [1, 2])$. The label is $y = \mathbf{1}\lbrace x > 0 \rbrace$ in the first block of 10 steps and its opposite in the next, alternating every 10 steps, drawn by {func}`prolearn.datasets.make_periodic`. Each step holds exactly one sample: the setting passes `samples_per_step=1`. The continuations that score each checkpoint hold one sample per step too. In every other respect the setting is that of [the Poisson setting](periodic-sampling.md), which holds a Poisson(1) number of samples per step. Both streams hold about 500 training samples, but here every step has one. So the stream is a series with one $x$ and one $y$ per time step, which a learner that reads one value per step can take. The Bayes risk is 0, from the sign of $x$ and the block's parity, and chance is 0.5.

A learner that ignores time has prospective risk 0.5, chance. Its prediction is the same at every future step, and the window of $H = 200$ future steps spans 10 full cycles: half its steps follow each rule.

The evaluation is as on [the Experiments index](index.md). The Transformer arms run on the CPU, with torch on 4 threads.

![Left: the label each task gives each input interval. Right: the active task at each step, above prospective risk over time, for the arms with time features or rotary steps](figures/periodic-single-risk.svg)

The arms without time, MLP, OMLP, Forest, OForest, TF and OTF, stay between 0.49 and 0.51. GRU and OGRU read the order of their context and each query's offset from its latest sample, but no step. Their means over seeds stay between 0.49 and 0.52, and their seeds between 0.46 and 0.53, so they stay at chance too. The arms without time have their own figures, of [risk over time](figures/periodic-single-risk-no-time.svg) and of [risk against training FLOPs](figures/periodic-single-flops-no-time.svg), not shown here.

Chronos-2 is a pretrained forecaster. At each checkpoint it reads the whole history in context, the labels as a series with $x$ as a covariate, and trains on nothing. Its means over seeds stay between 0.49 and 0.50, and its seeds between 0.49 and 0.51, so it stays at chance. It is drawn with the arms without time, in their figures. It trains on nothing, so the training-FLOPs figures leave it out. Its inference takes 44 to 112 million FLOPs per predicted sample, more as the context grows, estimated from a profile of the model.

DeepAR (Salinas et al. 2020) is an autoregressive recurrent forecaster, from `neuralforecast` 3.4.0. At each checkpoint it trains from new seeded weights on the whole history, the labels as a series with $x$ as a known input. Each fit runs 1000 steps with a context of 100 steps. It forecasts the median of each step's Student-t. It runs on the CPU, with torch on 3 threads, and is drawn with the arms without time. It is the only arm without time features that leaves chance. Its mean over seeds is 0.54 at step 100, 0.41 at step 200, 0.28 at step 250 and 0.07 at step 500. Its seeds fall unevenly. Seed 1 rises from 0.27 at step 350 to 0.50 at step 400, then drops to 0.12 at step 450. Its 3 seeds end at 0.03, 0.08 and 0.10 at step 500.

Pro-MLP stays above 0.41 through step 200, then falls by step 250 on every seed. Its 3 seeds are at 0.07, 0.07 and 0.08 at step 250, and at 0.01, 0.02 and 0.004 at step 500. Seed 0 rises to 0.23 at step 450, and is back at 0.01 at step 500. Pro-OMLP falls steadily from step 50. Its 3 seeds are at 0.34, 0.39 and 0.40 at step 100, and at 0.02, 0.04 and 0.03 at step 500.

Pro-Forest falls first, but not steadily on each seed. Its 3 seeds are at 0.43, 0.11 and 0.51 at step 100, and at 0.10, 0.06 and 0.35 at step 150. Seed 1 rises to 0.31 at step 250 and 0.30 at step 400. They end at 0.03, 0.10 and 0.04 at step 500.

Pro-OForest falls slowly. Its 3 seeds are at 0.25, 0.15 and 0.16 at step 500, the highest final risks of the arms with time features.

Pro-TF stays between 0.41 and 0.53 through step 300. Seed 1 falls to 0.04 at step 350, and every seed is below 0.03 from step 400. Its 3 seeds end at 0.02, 0.003 and 0.01 at step 500. Pro-OTF falls steadily from step 150. Its seeds are at 0.18, 0.16 and 0.23 at step 300, and at 0.02, 0.03 and 0.009 at step 500.

RoPE-TF's seeds 1 and 2 are at 0.18 and 0.11 at step 100, and seed 0 is at 0.04 at step 200. Seed 2 jumps to 0.96 at step 150, so it predicts the opposite of the active rule at almost every future step, then falls to 0.04 at step 200. From step 200 on, every seed stays below 0.05, and they end at 0.004, 0 and 0 at step 500. RoPE-OTF's seeds are at 0.05, 0.08 and 0.03 at step 150. They stay below 0.10 from then on, and end at 0.02, 0 and 0.04.

![Prospective risk against cumulative training FLOPs, for the arms with time features or rotary steps](figures/periodic-single-flops.svg)

By step 500, Pro-MLP has spent 0.86 to 2.2 billion training FLOPs across seeds, and Pro-OMLP 704 to 770 million, including the search of up to 10 AdaGrad steps before each update. Pro-Forest has spent 2.6 to 2.7 billion, and Pro-OForest 77 to 78 million, the fewest of these arms. The MLPs' FLOPs are measured. The trees' are estimated: Pro-Forest's from its node counts, and Pro-OForest's from River's source and each tree's node snapshot.

The Transformers spend more. By step 500, Pro-OTF has spent 1.25 trillion training FLOPs and RoPE-OTF 1.23 trillion, on every seed. Pro-TF has spent 2.4 to 3.3 trillion across seeds, and RoPE-TF 4.2 to 5.4 trillion. The batch arms refit at each checkpoint, and their counts include scoring the held-out samples for early stopping. Their FLOPs are measured. Each predicted sample costs 0.23 to 0.24 million inference FLOPs.

DeepAR's training FLOPs are in [the figure of the arms without time](figures/periodic-single-flops-no-time.svg). Each fit takes 122 trillion training FLOPs, the same at every checkpoint, since it runs 1000 steps on one batch that holds every window. By step 500 it has spent 1.22 quadrillion training FLOPs on each seed, the most of any arm, in 5.7 hours of training. Each predicted sample costs 0.59 to 0.60 million inference FLOPs. Its FLOPs are estimated by torch's FLOP counter, with oneDNN off so the counter sees the LSTM's matrix products.
