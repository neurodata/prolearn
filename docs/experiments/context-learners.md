# Context learners

A context learner keeps the latest $C$ samples as a context, and its prediction reads that context along with the query. [The context learner](../algorithms/transformer.md) defines the algorithm. Two models supply it here, the Transformer and the GRU. Each runs batch and online, and the Transformer runs with harmonic time features (Pro-), with the step through rotary attention (RoPE-), or without time. Each figure sets them beside the MLPs of the same mode, as baselines. Unlike the setting pages, these figures are not split by result.

The settings and their evaluation are those of [the Poisson switching task](periodic-sampling.md) and [steep drift](linear-drift-steep.md). A third setting, the switching task with one sample per step, differs from the Poisson one only in the count of samples per step. Each setting runs 3 seeds. The arms below have figures of risk against training FLOPs too, linked from each section.

## The switching task, Poisson samples

![Prospective risk over time on the Poisson switching task, for the batch context learners and the batch MLPs](figures/periodic-poisson-context-batch-risk.svg)

_**Figure 1.** The batch Transformers with time reach the Bayes risk, and the context learners without it stay at chance. Prospective risk, the mean of 3 seeds in bold and each seed thin. Dotted: chance. Dashed: Bayes risk. Single seeds above 0.6 are cut off at the top. Risk against training FLOPs is [here](figures/periodic-poisson-context-batch-flops.svg)._

![Prospective risk over time on the Poisson switching task, for the online context learners and the online MLPs](figures/periodic-poisson-context-online-risk.svg)

_**Figure 2.** The online Transformers with time leave chance and end near Pro-OMLP. Lines as in Figure 1. Risk against training FLOPs is [here](figures/periodic-poisson-context-online-flops.svg)._

Over the last quarter of the run, Pro-TF averages 0.016 and RoPE-TF 0.012, against Pro-MLP's 0.028. RoPE-TF leaves chance first, by step 100, but bounces before it settles. Pro-TF falls last, after Pro-MLP. TF, GRU and OGRU stay at chance: GRU and OGRU read the order of their samples but not the step. Online, RoPE-OTF averages 0.040 and Pro-OTF 0.064, against Pro-OMLP's 0.068. Pro-TF spends about 2,600 times Pro-MLP's training FLOPs, and the online Transformers about 1,700 times Pro-OMLP's.

## The switching task, one sample per step

![Prospective risk over time on the switching task with one sample per step, for the batch context learners and the batch MLPs](figures/periodic-single-context-batch-risk.svg)

_**Figure 3.** As with Poisson samples, the batch Transformers with time reach the Bayes risk, and TF and GRU stay at chance. Lines as in Figure 1. Risk against training FLOPs is [here](figures/periodic-single-context-batch-flops.svg)._

![Prospective risk over time on the switching task with one sample per step, for the online context learners and the online MLPs](figures/periodic-single-context-online-risk.svg)

_**Figure 4.** The online Transformers with time end near Pro-OMLP. Lines as in Figure 1. Risk against training FLOPs is [here](figures/periodic-single-context-online-flops.svg)._

Over the last quarter, RoPE-TF averages 0.006 and Pro-TF 0.010, against Pro-MLP's 0.038. Pro-TF spends about 1,800 times Pro-MLP's training FLOPs. Online, RoPE-OTF averages 0.030 and Pro-OTF 0.056, against Pro-OMLP's 0.042. TF, OTF, GRU and OGRU stay at chance.

## Steep drift

![Prospective risk over time on steep drift, for the batch context learners and the batch MLPs](figures/linear-drift-steep-context-batch-risk.svg)

_**Figure 5.** GRU reaches 0 by step 150. Pro-TF (monomial) reaches the Bayes risk at the end, and Pro-MLP (monomial) stays near it with spikes. TF tracks the drift without forecasting it, RoPE-TF swings between the Bayes risk and chance, and Pro-TF (Fourier) stays at chance with Pro-MLP (Fourier). Lines as in Figure 1. Risk against training FLOPs is [here](figures/linear-drift-steep-context-batch-flops.svg)._

![Prospective risk over time on steep drift, for the online context learners and the online MLPs](figures/linear-drift-steep-context-online-risk.svg)

_**Figure 6.** Pro-OMLP (monomial) stays at 0. OTF ends below OMLP, and Pro-OTF, RoPE-OTF and OGRU above it. Lines as in Figure 1. Risk against training FLOPs is [here](figures/linear-drift-steep-context-online-flops.svg)._

Harmonic features do not forecast the drift for the Transformers either. Pro-TF (Fourier) averages 0.486 over the last quarter, and Pro-OTF 0.422, above OTF's 0.212. RoPE-OTF ends above OTF on two seeds and near it on the third.

Monomials help the Transformer, but less than the MLP. Pro-TF (monomial) averages 0.080 against Pro-MLP (monomial)'s 0.070, and sits above it along the way. TF, without time, averages 0.204, below OMLP's 0.262 and above the arms with monomials. These runs do not show whether the Transformer's context, its training or its sparser checkpoints cause the gap to Pro-MLP (monomial). Its checkpoints fall every 50 steps, against 25 for Pro-MLP (monomial).

RoPE-TF swings between the Bayes risk and chance from checkpoint to checkpoint, and averages 0.166. These runs do not show why.

GRU is at 0 from step 150 on, on every seed. Each of its queries carries its offset from the latest step in its context, through a learned embedding (`TorchGRUClassifier`), which TF lacks. Fit on steps 1 to 150 of seed 0, GRU moves its boundary with the offset, about 0.36 per step against the drift's 0.4, and the gap of 20 between the classes absorbs the lag over 50 steps. With every query given an offset of 1, its error on the same futures rises to 0.37. OGRU reads the same offsets and stays just below chance, at 0.450. These runs do not show why. Whether to relabel the arm or drop the offsets is #182.

The batch Transformers spend hundreds of times the batch MLPs' training FLOPs: Pro-TF (monomial) about 130 times Pro-MLP (monomial)'s.

**Devices.** TF and Pro-TF (monomial) also ran one seed on the GPU, through Metal. Those runs are in `docs/experiments/devices/linear-drift-steep-metal.json` and are not drawn. With one seed on Metal, they do not show whether the device shifts risk. Metal trained in about half the CPU's time.

## Size and context

The default batch Transformer has about 100,000 weights. Pro-MLP, the [32, 32] MLP with harmonic time features, has 2,786. This section asks whether a Transformer with as many weights as Pro-MLP reaches its prospective risk, and at what training FLOPs (#180).

The small Transformer has `d_model` 16, 2 heads, one block, a feedforward of 32 and a context of 8 samples. Every other setting is that of the default batch Transformer. With harmonic features it has 2,946 weights, against Pro-MLP's 2,786. Without time it has 2,146, against MLP's 1,186. It runs as TF (small) without time, Pro-TF (small) with harmonic features and RoPE-TF (small) with rotary steps. With one sample per step, RoPE-TF (small, context 64) has the same sizes with the default context of 64. The small arms ran from commit `c2f8f89` on Skipjack, on CPUs, and RoPE-TF (small, context 64) from `c39b41d`.

![Prospective risk over time on the switching task with one sample per step, for the small Transformers, the MLPs and the default Transformers](figures/periodic-single-small-tf-risk.svg)

_**Figure 7.** With harmonic features, the small Transformer reaches the Bayes risk, as Pro-TF and Pro-MLP do. Without time it stays at chance, and with rotary steps it stays near chance. With rotary steps and a context of 64, it leaves chance but does not settle. Lines as in Figure 1._

![Prospective risk against cumulative training FLOPs on the switching task with one sample per step, for the small Transformers](figures/periodic-single-small-tf-flops.svg)

_**Figure 8.** Pro-TF (small) spends 35 to 61 times Pro-MLP's training FLOPs to leave chance, and 60 to 270 times fewer than Pro-TF. Prospective risk against cumulative training FLOPs, for the arms of Figure 7. Lines as in Figure 1._

**Risk with one sample per step.** Over the last quarter of the run, Pro-TF (small) has risk 0.006, 0.018 and 0.002 on seeds 0 to 2. Pro-TF has 0.010, 0.008 and 0.012, and Pro-MLP 0.084, 0.026 and 0.006. Each seed shares one stream across the arms. On every seed, Pro-TF (small) ends below Pro-MLP. Against Pro-TF it is lower on two seeds and higher on one, so 3 seeds do not separate the two.

RoPE-TF (small) does not learn the task. Its last-quarter risk is 0.500, 0.404 and 0.474, while the default RoPE-TF reaches 0.006 on average. TF (small) stays at chance, as TF does. RoPE-TF (small) differs from RoPE-TF in its size and in its context, 8 samples against 64. With one sample per step, a context of 8 spans 8 steps, fewer than the 10 between switches. RoPE-TF (small, context 64) keeps the small size and restores the context of 64. Its last-quarter risk is 0.304, 0.284 and 0.224, below RoPE-TF (small) on every seed. So the short context accounts for part of the failure. The size accounts for the rest: at the same context, the small model stays far above RoPE-TF's 0.006. Its risk does not settle either. Each seed leaves chance by step 200 or 300, then swings between about 0.1 and 0.5 from checkpoint to checkpoint. These runs do not show why. By step 500 it has trained with 1.4e11 to 1.8e11 FLOPs, about 4 times RoPE-TF (small) and about a thirtieth of RoPE-TF.

**Cost with one sample per step.** Pro-TF (small) first drops below risk 0.1 at steps 300, 350 and 250, after 6.2e9, 1.1e10 and 5.6e9 training FLOPs. Pro-MLP gets there at step 250 on each seed, after 1.5e8 to 1.8e8 FLOPs. Pro-TF gets there at steps 350 to 400, after 6.9e11 to 1.7e12. Seed by seed, the small Transformer needs 60 to 270 times fewer FLOPs than Pro-TF, and 35 to 61 times more than Pro-MLP. A prediction costs about 6,400 FLOPs for Pro-TF (small), against 5,400 for Pro-MLP and 238,000 for Pro-TF.

![Prospective risk over time on steep drift, for the small Transformers, the MLPs and the default Transformers](figures/linear-drift-steep-small-tf-risk.svg)

_**Figure 9.** On steep drift the small Transformers track the default ones: TF (small) and RoPE-TF (small) end below chance, and Pro-TF (Fourier, small) stays at chance. Lines as in Figure 1._

![Prospective risk against cumulative training FLOPs on steep drift, for the small Transformers](figures/linear-drift-steep-small-tf-flops.svg)

_**Figure 10.** The small Transformers reach the default ones' risk with hundreds of times fewer training FLOPs. Prospective risk against cumulative training FLOPs, for the arms of Figure 9. Lines as in Figure 1._

**Steep drift.** Over the last quarter, TF (small) averages 0.210 against TF's 0.204, and RoPE-TF (small) 0.194 against RoPE-TF's 0.166. Their seeds spread widely: RoPE-TF (small) has 0.040, 0.352 and 0.186. Pro-TF (Fourier, small) stays at chance, 0.488, as Pro-TF (Fourier) and Pro-MLP (Fourier) do. TF (small) ends after 2.8e10 training FLOPs, against TF's 4.5e12. RoPE-TF (small) ends after 3.1e10, against RoPE-TF's 1.0e13. These are means over seeds at step 500.

**Result.** On the switching task, a Transformer with as many weights as Pro-MLP reaches its prospective risk when it reads harmonic features. It spends 35 to 61 times Pro-MLP's training FLOPs to get there, against about 1,800 times for the default Pro-TF. A prediction costs about 1.2 times Pro-MLP's FLOPs. Rotary steps carry over to the small model only in part. With a context of 8 it stays near chance, and with a context of 64 it ends near 0.27, against 0.006 for the default RoPE-TF. On steep drift, shrinking the Transformer leaves its risk about where it was, at under a hundredth of the training FLOPs. Matching Pro-MLP's weights does not match its training FLOPs, so weight count alone does not explain the gap. These runs do not show which part of the Transformer or its training costs the extra FLOPs.

## Across settings

Mean prospective risk over the last quarter of each run, over 3 seeds. A star marks an arm significantly below chance, by the rule of [the Experiments index](index.md). A dash marks an arm a setting did not run.

| Arm | Poisson switching | One sample per step | Steep drift |
| --- | --- | --- | --- |
| MLP | 0.500 | 0.498 | 0.472 |
| Pro-MLP | 0.028\* | 0.038\* | 0.494 |
| Pro-MLP (monomial) | – | – | 0.070\* |
| TF | 0.500 | 0.498 | 0.204\* |
| Pro-TF | 0.016\* | 0.010\* | 0.486 |
| Pro-TF (monomial) | – | – | 0.080\* |
| RoPE-TF | 0.012\* | 0.006\* | 0.166\* |
| GRU | 0.508 | 0.498 | 0.000\* |
| OMLP | 0.502 | 0.500 | 0.262\* |
| Pro-OMLP | 0.068\* | 0.042\* | 0.320\* |
| Pro-OMLP (monomial) | – | – | 0.000\* |
| OTF | 0.500 | 0.500 | 0.212\* |
| Pro-OTF | 0.064\* | 0.056\* | 0.422\* |
| RoPE-OTF | 0.040\* | 0.030\* | 0.286\* |
| OGRU | 0.494 | 0.504 | 0.450 |

On these settings, the time features decide more than the model. In batch, a Transformer with harmonic features does what an MLP with them does: it reaches the Bayes risk on the switching task and stays at chance on drift. With monomials, both forecast the drift. Without time, the Transformer stays at chance on the switching task, as the MLP does.

Rotary steps are the only time features that put the Transformer below chance on all three settings. Among the arms in the table, RoPE-TF ends lowest on the switching task. On drift it swings from checkpoint to checkpoint, and the small model swings on the switching task too.

GRU reaches 0 on drift and stays at chance on the switching task. Its offset embedding explains the drift result, and #182 asks whether to keep it. These runs do not show why it fails on the switching task.

The context learners cost one to three thousand times the MLPs' training FLOPs on the switching task, and hundreds of times on drift. Shrinking the Transformer to Pro-MLP's weights cuts that about a hundredfold, as the section above shows.
