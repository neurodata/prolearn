# Context learners

The Transformers and the GRUs share one algorithm, [the context learner](../algorithms/transformer.md). Each keeps a context of recent samples and predicts from it. The Transformers are TF without time, Pro-TF with harmonic time features and RoPE-TF with rotary steps. The GRU reads the order of its context and each query's offset from the latest sample, but not the step. Each runs in batch and online modes, and O marks the online arm: OTF, Pro-OTF, RoPE-OTF and OGRU. [The Algorithms index](../algorithms/index.md) describes each arm.

This page sets them beside the MLPs on three settings, with the evaluation of each setting's page. The batch figures add MLP and Pro-MLP, and the online figures OMLP and Pro-OMLP. Their questions cut across settings. Why does RoPE swing between checkpoints? Do the GRU's offsets leak the step (#182)? What do size and context buy, at 100 to 1,000 times the MLP's training FLOPs?

## The simplest switching task

Two tasks take turns every 10 steps, and each step holds a Poisson number of samples, with mean 1. [Its page](periodic-sampling.md) defines the setting and draws the MLPs and the trees.

![Prospective risk over time on the Poisson switching task, for the batch context learners beside MLP and Pro-MLP](figures/periodic-poisson-context-batch.svg)

_**Figure 1.** Batch learners with time leave chance, and those without stay there. Prospective risk, the mean of 3 seeds in bold and each seed thin. Dotted: chance. Dashed: Bayes risk. Single seeds above 0.6 are cut off at the top._

![Prospective risk over time on the Poisson switching task, for the online context learners beside OMLP and Pro-OMLP](figures/periodic-poisson-context-online.svg)

_**Figure 2.** The online learners with time leave chance too, and RoPE-OTF falls fastest. Lines as in Figure 1._

![Prospective risk against cumulative training FLOPs on the Poisson switching task, for the context learners and the MLPs](figures/periodic-poisson-context-flops.svg)

_**Figure 3.** The Transformers spend about a thousand times the MLPs' training FLOPs. Prospective risk against cumulative training FLOPs, for the arms of Figures 1 and 2. Batch dashed, online solid._

**Result.** Over the last quarter of the run, RoPE-TF averages 0.012, Pro-TF 0.017 and Pro-MLP 0.027. RoPE-TF leaves chance earliest, by step 100, but bounces before it settles. Pro-TF leaves chance last, near step 300. Online, RoPE-OTF ends at 0.040, Pro-OTF at 0.064 and Pro-OMLP at 0.069. Over the same quarter, TF and OTF average 0.500, GRU 0.508 and OGRU 0.493. By step 500, Pro-TF has trained with 2.9e12 FLOPs, about 2,600 times Pro-MLP's 1.1e9. Pro-OTF has 8.3e11, about 1,700 times Pro-OMLP's.

## One sample per step

The same task with exactly one sample per step. It has no setting page. [The forecasters page](forecasters.md) draws its MLPs and trees beside the forecasters.

![Prospective risk over time on the periodic task with one sample per step, for the batch context learners beside MLP and Pro-MLP](figures/periodic-single-context-batch.svg)

_**Figure 4.** RoPE-TF leaves chance first and Pro-TF last, and both reach the Bayes risk. Lines as in Figure 1._

![Prospective risk over time on the periodic task with one sample per step, for the online context learners beside OMLP and Pro-OMLP](figures/periodic-single-context-online.svg)

_**Figure 5.** RoPE-OTF falls fastest online too. Lines as in Figure 1._

![Prospective risk against cumulative training FLOPs on the periodic task with one sample per step, for the context learners and the MLPs](figures/periodic-single-context-flops.svg)

_**Figure 6.** The Transformers reach the MLPs' risk at about a thousand times their training FLOPs. Prospective risk against cumulative training FLOPs, for the arms of Figures 4 and 5. Batch dashed, online solid._

**Result.** Over the last quarter, RoPE-TF averages 0.007, Pro-TF 0.010 and Pro-MLP 0.039. Online, RoPE-OTF averages 0.030, Pro-OMLP 0.043 and Pro-OTF 0.055. RoPE-TF swings once more: one seed rises above 0.6 between steps 100 and 200 before it settles. TF averages 0.497, OTF 0.500, GRU 0.498 and OGRU 0.503. By step 500, Pro-TF has trained with 2.8e12 FLOPs, about 1,900 times Pro-MLP's 1.5e9.

## Steep drift

The boundary between two classes moves 0.4 per step, with 20 samples per step. [Its page](linear-drift-steep.md) defines the setting and draws the MLPs and the trees. Here, Pro-MLP (monomial) and Pro-TF (monomial) join the batch figure, and Pro-OMLP (monomial) the online one. They read monomials of $t$ on a window that reaches $H$ steps ahead. Pro-MLP, Pro-OMLP and Pro-TF read harmonic features, and are labeled (Fourier) on drift.

![Prospective risk over time on steep drift, for the batch context learners beside the batch MLPs](figures/linear-drift-steep-context-batch.svg)

_**Figure 7.** GRU is at 0 from step 150 on, Pro-TF (monomial) ends at the Bayes risk, and RoPE-TF swings between the Bayes risk and chance. Lines as in Figure 1. MLP, the Pro-MLPs and RoPE-TF are scored every 25 steps, the others every 50. Pro-MLP (monomial) starts at $t = 25$ and Pro-TF (monomial) at $t = 50$._

![Prospective risk over time on steep drift, for the online context learners beside the online MLPs](figures/linear-drift-steep-context-online.svg)

_**Figure 8.** Pro-OMLP (monomial) reaches 0, and the online context learners track the drift no better than OMLP. Lines as in Figure 1. OMLP and Pro-OMLP (Fourier) are scored every 25 steps, the others every 50. Pro-OMLP (monomial) starts at $t = 50$._

![Prospective risk against cumulative training FLOPs on steep drift, for the context learners and the MLPs](figures/linear-drift-steep-context-flops.svg)

_**Figure 9.** The context learners spend 100 to 1,000 times the MLPs' training FLOPs. Prospective risk against cumulative training FLOPs, for the arms of Figures 7 and 8. Batch dashed, online solid._

**Result.** Over the last quarter, GRU averages 0.000, Pro-MLP (monomial) 0.070 and Pro-TF (monomial) 0.080. TF averages 0.203 and RoPE-TF 0.166, near OMLP's 0.263 and the 0.24 of a boundary fitted midway. Pro-TF (Fourier) sits at chance, 0.486, as Pro-MLP (Fourier) does. Online, Pro-OMLP (monomial) reaches 0.000, while OTF ends at 0.211, RoPE-OTF at 0.287, Pro-OTF at 0.421 and OGRU at 0.450.

The monomials help the Transformer, but less than the MLPs. Pro-TF (monomial) stays below TF and ends at the Bayes risk, but sits above Pro-MLP (monomial) along the way. These runs do not show whether the Transformer's context, its training or its sparser checkpoints cause that gap.

RoPE-TF swings between the Bayes risk and chance from checkpoint to checkpoint. These runs do not show why.

GRU is at 0 from step 150 on, on every seed. Each of its queries carries its offset from the latest step in its context, through a learned embedding (`TorchGRUClassifier`), which TF lacks. Fit on steps 1 to 150 of seed 0, GRU moves its boundary with the offset, about 0.36 per step against the drift's 0.4. The gap of 20 between the classes absorbs the lag over 50 steps. With every query given an offset of 1, its error on the same futures rises to 0.37. OGRU reads the same offsets and stays just below chance. These runs do not show why (#182).

**Devices.** TF and Pro-TF (monomial) also ran one seed on the GPU, through Metal. Those runs are in `docs/experiments/devices/linear-drift-steep-metal.json` and are not drawn. With one seed on Metal, they do not show whether the device shifts risk. Metal trained in about half the CPU's time.

## Size and context

The default batch Transformer has about 100,000 weights. Pro-MLP, the [32, 32] MLP with harmonic time features, has 2,786. This section asks whether a Transformer with as many weights as Pro-MLP reaches its prospective risk, and at what training FLOPs (#180).

**Learners.** The small Transformer has `d_model` 16, 2 heads, one block, a feedforward of 32 and a context of 8 samples. Every other setting is that of the default batch Transformer. With harmonic features it has 2,946 weights, against Pro-MLP's 2,786. Without time it has 2,146, against MLP's 1,186. It runs as TF (small) without time, Pro-TF (small) with harmonic features and RoPE-TF (small) with rotary steps. On the periodic task, RoPE-TF (small, context 64) has the same sizes with the default context of 64. The figures set them beside MLP, Pro-MLP and the default TF, Pro-TF and RoPE-TF. The small arms ran from commit `c2f8f89` on Skipjack, on CPUs, and RoPE-TF (small, context 64) from `c39b41d`.

### One sample per step

![Prospective risk over time on the periodic task with one sample per step, for the small Transformers, the MLPs and the default Transformers](figures/periodic-single-small-tf-risk.svg)

_**Figure 10.** With harmonic features, the small Transformer reaches the Bayes risk, as Pro-TF and Pro-MLP do. Without time it stays at chance, and with rotary steps it stays near chance. With rotary steps and a context of 64, it leaves chance but does not settle. Each arm has a color of its own. Lines as in Figure 1._

![Prospective risk against cumulative training FLOPs on the periodic task with one sample per step](figures/periodic-single-small-tf-flops.svg)

_**Figure 11.** Pro-TF (small) spends 35 to 61 times Pro-MLP's training FLOPs to leave chance, and 60 to 270 times fewer than Pro-TF. Prospective risk against cumulative training FLOPs, for the arms of Figure 10. Lines as in Figure 10._

**Risk.** Over the last quarter of the run, Pro-TF (small) has risk 0.006, 0.018 and 0.002 on seeds 0 to 2. Pro-TF has 0.010, 0.008 and 0.012, and Pro-MLP 0.084, 0.026 and 0.006. Each seed shares one stream across the arms. On every seed, Pro-TF (small) ends below Pro-MLP. Against Pro-TF it is lower on two seeds and higher on one, so 3 seeds do not separate the two.

RoPE-TF (small) does not learn the task. Its last-quarter risk is 0.500, 0.404 and 0.474, while the default RoPE-TF reaches 0.006 on average. TF (small) stays at chance, as TF does. RoPE-TF (small) differs from RoPE-TF in its size and in its context, 8 samples against 64. With one sample per step, a context of 8 spans 8 steps, fewer than the 10 between switches. RoPE-TF (small, context 64) keeps the small size and restores the context of 64. Its last-quarter risk is 0.304, 0.284 and 0.224, below RoPE-TF (small) on every seed. So the short context accounts for part of the failure. The size accounts for the rest: at the same context, the small model stays far above RoPE-TF's 0.006. Its risk does not settle either. Each seed leaves chance by step 200 or 300, then swings between about 0.1 and 0.5 from checkpoint to checkpoint. These runs do not show why. By step 500 it has trained with 1.4e11 to 1.8e11 FLOPs, about 4 times RoPE-TF (small) and about a thirtieth of RoPE-TF.

**Cost.** Pro-TF (small) first drops below risk 0.1 at steps 300, 350 and 250, after 6.2e9, 1.1e10 and 5.6e9 training FLOPs. Pro-MLP gets there at step 250 on each seed, after 1.5e8 to 1.8e8 FLOPs. Pro-TF gets there at steps 350 to 400, after 6.9e11 to 1.7e12. Seed by seed, the small Transformer needs 60 to 270 times fewer FLOPs than Pro-TF, and 35 to 61 times more than Pro-MLP. A prediction costs about 6,400 FLOPs for Pro-TF (small), against 5,400 for Pro-MLP and 238,000 for Pro-TF.

### Steep drift

![Prospective risk over time on steep linear drift, for the small Transformers, the MLPs and the default Transformers](figures/linear-drift-steep-small-tf-risk.svg)

_**Figure 12.** The small Transformers track the default ones: TF (small) and RoPE-TF (small) end below chance, and Pro-TF (Fourier, small) stays at chance. Lines as in Figure 10._

![Prospective risk against cumulative training FLOPs on steep linear drift](figures/linear-drift-steep-small-tf-flops.svg)

_**Figure 13.** The small Transformers reach the default ones' risk with hundreds of times fewer training FLOPs. Prospective risk against cumulative training FLOPs, for the arms of Figure 12. Lines as in Figure 10._

**Risk.** Over the last quarter, TF (small) averages 0.210 against TF's 0.204, and RoPE-TF (small) 0.194 against RoPE-TF's 0.166. Their seeds spread widely: RoPE-TF (small) has 0.040, 0.352 and 0.186. Pro-TF (Fourier, small) stays at chance, 0.488, as Pro-TF (Fourier) and Pro-MLP (Fourier) do.

**Cost.** TF (small) ends after 2.8e10 training FLOPs, against TF's 4.5e12. RoPE-TF (small) ends after 3.1e10, against RoPE-TF's 1.0e13. These are means over seeds at step 500.

### Result

On the periodic task, a Transformer with as many weights as Pro-MLP reaches its prospective risk when it reads harmonic features. It spends 35 to 61 times Pro-MLP's training FLOPs to get there, against about 1,800 times for the default Pro-TF. A prediction costs about 1.2 times Pro-MLP's FLOPs. Rotary steps carry over to the small model only in part. With a context of 8 it stays near chance, and with a context of 64 it ends near 0.27, against 0.006 for the default RoPE-TF. On steep drift, shrinking the Transformer leaves its risk about where it was, at under a hundredth of the training FLOPs. Matching Pro-MLP's weights does not match its training FLOPs, so weight count alone does not explain the gap. These runs do not show which part of the Transformer or its training costs the extra FLOPs.

## Across settings

**Table 1.** Prospective risk over the last quarter of the run, the mean over 3 seeds of each seed's mean over that quarter. Chance is 0.5 and the Bayes risk 0 in each setting. A dash marks an arm that did not run. On drift, Pro-MLP, Pro-OMLP and Pro-TF read harmonic features, and the monomial arms run only there.

| Arm | Poisson switching | One sample per step | Steep drift |
| :-- | --: | --: | --: |
| MLP | 0.500 | 0.499 | 0.473 |
| Pro-MLP | 0.027 | 0.039 | 0.493 |
| Pro-MLP (monomial) | – | – | 0.070 |
| OMLP | 0.502 | 0.500 | 0.263 |
| Pro-OMLP | 0.069 | 0.043 | 0.320 |
| Pro-OMLP (monomial) | – | – | 0.000 |
| TF | 0.500 | 0.497 | 0.203 |
| Pro-TF | 0.017 | 0.010 | 0.486 |
| Pro-TF (monomial) | – | – | 0.080 |
| RoPE-TF | 0.012 | 0.007 | 0.166 |
| OTF | 0.500 | 0.500 | 0.211 |
| Pro-OTF | 0.064 | 0.055 | 0.421 |
| RoPE-OTF | 0.040 | 0.030 | 0.287 |
| GRU | 0.508 | 0.498 | 0.000 |
| OGRU | 0.493 | 0.503 | 0.450 |
| TF (small) | – | 0.500 | 0.209 |
| Pro-TF (small) | – | 0.008 | 0.488 |
| RoPE-TF (small) | – | 0.459 | 0.193 |
| RoPE-TF (small, context 64) | – | 0.271 | – |

**Findings.** On the two periodic settings, a context learner leaves chance only when it reads time, through harmonic features or rotary steps. A context of past samples alone does not reveal the phase: TF, OTF, GRU and OGRU stay at chance. With time, the batch Transformers end at or below Pro-MLP's risk, and RoPE-TF lowest, at about a thousand times its training FLOPs. On steep drift the ranking changes. Harmonic features do not forecast the drift in any family. Only the monomials and the GRU's offsets do. GRU reaches 0 there but stays at chance on the periodic settings. Its offsets let it extrapolate a steady drift, but they do not reveal the task's phase. RoPE swings between checkpoints on all three settings, and these runs do not show why. On the periodic task, a small Transformer with harmonic features keeps the default one's risk and reaches risk 0.1 with 60 to 270 times fewer training FLOPs. Most of the default's cost buys no risk there.
