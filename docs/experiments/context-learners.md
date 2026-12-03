# Context learners

The Transformers and the GRUs share one algorithm, [the context learner](../algorithms/transformer.md). Each keeps a context of recent samples and predicts from it. The Transformers are TF without time, Pro-TF with harmonic time features and RoPE-TF with rotary steps. The GRU reads the order of its context and each query's offset from the latest sample, but not the step. Each runs in batch and online modes, and O marks the online arm: OTF, Pro-OTF, RoPE-OTF and OGRU. [The Algorithms index](../algorithms/index.md) describes each arm.

They run beside the MLPs on three settings, with the evaluation of each setting's page. The batch figures add MLP and Pro-MLP, and the online figures OMLP and Pro-OMLP. Their questions cut across settings. Why does RoPE swing between checkpoints? Do the GRU's offsets leak the step (#182)? What do size and context buy, at two to three orders of magnitude more training FLOPs than the MLPs?

## The simplest switching task

Two tasks take turns every 10 steps, and each step holds a Poisson number of samples, with mean 1. [Its page](periodic-sampling.md) defines the setting and draws the MLPs and the trees.

![Prospective risk over time on the Poisson switching task, for the batch context learners beside MLP and Pro-MLP](figures/periodic-poisson-context-batch.svg)

_**Figure 1.** Batch learners with time leave chance, and those without stay there. Prospective risk, the mean of 3 seeds in bold and each seed thin. Dotted: chance. Dashed: Bayes risk. Single seeds above 0.6 are cut off at the top._

![Prospective risk over time on the Poisson switching task, for the online context learners beside OMLP and Pro-OMLP](figures/periodic-poisson-context-online.svg)

_**Figure 2.** The online learners with time leave chance too, and RoPE-OTF falls fastest. Lines as in Figure 1._

![Prospective risk against cumulative training FLOPs on the Poisson switching task, for the context learners and the MLPs](figures/periodic-poisson-context-flops.svg)

_**Figure 3.** The Transformers' curves sit about three orders of magnitude to the right of the MLPs'. Prospective risk against cumulative training FLOPs, for the arms of Figures 1 and 2. Batch dashed, online solid._

**Result.** The batch arms with time stay at chance for a while, then fall steeply. RoPE-TF leaves chance first, but bounces before it settles. Pro-TF leaves chance last. All three end near the Bayes risk. The online arms with time start falling sooner and descend more gradually. RoPE-OTF falls fastest, and Pro-OTF and Pro-OMLP are still falling at the last checkpoint. TF, OTF, GRU and OGRU stay at chance throughout.

## One sample per step

The same task with exactly one sample per step. It has no setting page. [The forecasters page](forecasters.md) draws its MLPs and trees beside the forecasters.

![Prospective risk over time on the periodic task with one sample per step, for the batch context learners beside MLP and Pro-MLP](figures/periodic-single-context-batch.svg)

_**Figure 4.** RoPE-TF leaves chance first and Pro-TF last, and both reach the Bayes risk. Lines as in Figure 1._

![Prospective risk over time on the periodic task with one sample per step, for the online context learners beside OMLP and Pro-OMLP](figures/periodic-single-context-online.svg)

_**Figure 5.** RoPE-OTF falls fastest online too. Lines as in Figure 1._

![Prospective risk against cumulative training FLOPs on the periodic task with one sample per step, for the context learners and the MLPs](figures/periodic-single-context-flops.svg)

_**Figure 6.** The Transformers reach the MLPs' risk only after about three orders of magnitude more training FLOPs. Prospective risk against cumulative training FLOPs, for the arms of Figures 4 and 5. Batch dashed, online solid._

**Result.** RoPE-TF leaves chance first. One seed jumps above chance once, and then all three settle at the Bayes risk. Pro-MLP drops in one checkpoint and stays low, apart from a late spike on one seed. Pro-TF stays at chance longest, then drops to the Bayes risk within a checkpoint. Online, RoPE-OTF drops early and stays low. Pro-OMLP and Pro-OTF fall gradually, Pro-OTF later, and both near the Bayes risk at the end. TF, OTF, GRU and OGRU stay at chance.

## Steep drift

The boundary between two classes moves 0.4 per step, with 20 samples per step. [Its page](linear-drift-steep.md) defines the setting and draws the MLPs and the trees. Here, Pro-MLP (monomial) and Pro-TF (monomial) join the batch figure, and Pro-OMLP (monomial) the online one. They read monomials of $t$ on a window that reaches $H$ steps ahead. Pro-MLP, Pro-OMLP and Pro-TF read harmonic features, and are labeled (Fourier) on drift.

![Prospective risk over time on steep drift, for the batch context learners beside the batch MLPs](figures/linear-drift-steep-context-batch.svg)

_**Figure 7.** GRU drops to the Bayes risk by step 100 and stays there. The monomial arms drop near it early, and RoPE-TF swings between the Bayes risk and chance. Lines as in Figure 1. MLP, the Pro-MLPs and RoPE-TF are scored every 25 steps, the others every 50. Pro-MLP (monomial) starts at $t = 25$ and Pro-TF (monomial) at $t = 50$._

![Prospective risk over time on steep drift, for the online context learners beside the online MLPs](figures/linear-drift-steep-context-online.svg)

_**Figure 8.** Pro-OMLP (monomial) sits at the Bayes risk. OMLP and the online Transformers fall from chance and level off below it, and OGRU stays just below chance. Lines as in Figure 1. OMLP and Pro-OMLP (Fourier) are scored every 25 steps, the others every 50. Pro-OMLP (monomial) starts at $t = 50$._

![Prospective risk against cumulative training FLOPs on steep drift, for the context learners and the MLPs](figures/linear-drift-steep-context-flops.svg)

_**Figure 9.** The context learners' curves sit two to three orders of magnitude to the right of the MLPs'. Prospective risk against cumulative training FLOPs, for the arms of Figures 7 and 8. Batch dashed, online solid._

**Result.** GRU drops to the Bayes risk by step 100 on every seed and stays there. Pro-MLP (monomial) and Pro-TF (monomial) drop near the Bayes risk early and stay low, with spikes between checkpoints. Pro-TF (monomial)'s spikes are larger and more frequent, and it ends at the Bayes risk. TF and RoPE-TF fall from chance and level off near the risk of a boundary fitted midway, with wide swings between checkpoints. Pro-TF (Fourier) stays at chance, as Pro-MLP (Fourier) does. Online, Pro-OMLP (monomial) sits at the Bayes risk. OTF and RoPE-OTF level off near OMLP, with a wider spread across seeds. Pro-OTF levels off well above them, and OGRU just below chance.

The monomials help the Transformer, but less than the MLPs. Pro-TF (monomial) stays below TF, but swings above Pro-MLP (monomial) along the way. These runs do not show whether the Transformer's context, its training or its sparser checkpoints cause that gap.

RoPE-TF swings between the Bayes risk and chance from checkpoint to checkpoint. These runs do not show why.

GRU sits at the Bayes risk on every seed. Each of its queries carries its offset from the latest step in its context, through a learned embedding (`TorchGRUClassifier`), which TF lacks. Fit on the first 150 steps of one seed, GRU moves its boundary with the offset, close to the drift's rate. The gap between the classes absorbs the lag over the horizon. With every query given the same offset, its error on the same futures rises far above the Bayes risk. OGRU reads the same offsets and stays just below chance. These runs do not show why (#182).

**Devices.** TF and Pro-TF (monomial) also ran one seed on the GPU, through Metal. Those runs are in `docs/experiments/devices/linear-drift-steep-metal.json` and are not drawn. With one seed on Metal, they do not show whether the device shifts risk. Metal trained faster than the CPUs.

## Size and context

The default batch Transformer has dozens of times Pro-MLP's weights. Does a Transformer with as many weights as Pro-MLP reach its prospective risk, and at what training FLOPs (#180)?

**Learners.** The small Transformer has `d_model` 16, 2 heads, one block, a feedforward of 32 and a context of 8 samples. Every other setting is that of the default batch Transformer. With harmonic features it has about as many weights as Pro-MLP. Without time it has about twice MLP's. It runs as TF (small) without time, Pro-TF (small) with harmonic features and RoPE-TF (small) with rotary steps. On the periodic task, RoPE-TF (small, context 64) has the same sizes with the default context of 64. The figures set them beside MLP, Pro-MLP and the default TF, Pro-TF and RoPE-TF. The small arms ran from commit `c2f8f89` on Skipjack, on CPUs, and RoPE-TF (small, context 64) from `c39b41d`.

### One sample per step

![Prospective risk over time on the periodic task with one sample per step, for the small Transformers, the MLPs and the default Transformers](figures/periodic-single-small-tf-risk.svg)

_**Figure 10.** With harmonic features, the small Transformer reaches the Bayes risk, as Pro-TF and Pro-MLP do. Without time it stays at chance, and with rotary steps it stays near chance. With rotary steps and a context of 64, it leaves chance but does not settle. Each arm has a color of its own. Lines as in Figure 1._

![Prospective risk against cumulative training FLOPs on the periodic task with one sample per step](figures/periodic-single-small-tf-flops.svg)

_**Figure 11.** Pro-TF (small) leaves chance more than an order of magnitude to the right of Pro-MLP and about two orders to the left of Pro-TF. Prospective risk against cumulative training FLOPs, for the arms of Figure 10. Lines as in Figure 10._

**Risk.** Pro-TF (small) stays at chance, then drops to the Bayes risk within a checkpoint, as Pro-TF does. On each seed it drops no earlier than Pro-MLP and no later than Pro-TF. Each seed shares one stream across the arms. On every seed, Pro-TF (small) ends at or below Pro-MLP, and 3 seeds do not separate it from Pro-TF.

RoPE-TF (small) does not learn the task. It stays near chance, with brief dips on some seeds. TF (small) stays at chance, as TF does. RoPE-TF (small) differs from RoPE-TF in its size and in its context, 8 samples against 64. With one sample per step, a context of 8 spans fewer steps than the 10 between switches. RoPE-TF (small, context 64) keeps the small size and restores the context of 64. It leaves chance by step 200 or 300 on each seed, then swings between near chance and well below it from checkpoint to checkpoint. It sits below RoPE-TF (small) on every seed, but far above RoPE-TF. So the short context accounts for part of the failure, and the size for the rest. These runs do not show why it swings.

**Cost.** A prediction costs Pro-TF (small) about what it costs Pro-MLP, and Pro-TF dozens of times more.

### Steep drift

![Prospective risk over time on steep linear drift, for the small Transformers, the MLPs and the default Transformers](figures/linear-drift-steep-small-tf-risk.svg)

_**Figure 12.** The small Transformers track the default ones: TF (small) and RoPE-TF (small) end below chance, and Pro-TF (Fourier, small) stays at chance. Lines as in Figure 10._

![Prospective risk against cumulative training FLOPs on steep linear drift](figures/linear-drift-steep-small-tf-flops.svg)

_**Figure 13.** The small Transformers' curves sit about two orders of magnitude to the left of the default ones', at about the same risk. Prospective risk against cumulative training FLOPs, for the arms of Figure 12. Lines as in Figure 10._

**Risk.** TF (small) and RoPE-TF (small) swing widely between checkpoints, as TF and RoPE-TF do, and level off about where they do. Pro-TF (Fourier, small) stays at chance, as Pro-TF (Fourier) and Pro-MLP (Fourier) do.

### Result

On the periodic task, a Transformer with as many weights as Pro-MLP reaches its prospective risk when it reads harmonic features. It needs more training FLOPs than Pro-MLP, but far fewer than the default Pro-TF. A prediction costs about as much as Pro-MLP's. Rotary steps carry over to the small model only in part. With a context of 8 it stays near chance, and with a context of 64 it leaves chance but does not settle. On steep drift, shrinking the Transformer leaves its risk about where it was, at a small fraction of the training FLOPs. Matching Pro-MLP's weights does not match its training FLOPs, so weight count alone does not explain the gap. These runs do not show which part of the Transformer or its training costs the extra FLOPs.

## Across settings

On the two periodic settings, a context learner leaves chance only when it reads time, through harmonic features or rotary steps. A context of past samples alone does not reveal the phase: TF, OTF, GRU and OGRU stay at chance. With time, the batch Transformers fall to about Pro-MLP's risk, and 3 seeds do not rank them. They get there after about three orders of magnitude more training FLOPs. On steep drift the picture changes. Harmonic features do not forecast the drift in any family. Only the monomials and the GRU's offsets do. GRU reaches the Bayes risk there but stays at chance on the periodic settings. Its offsets let it extrapolate a steady drift, but they do not reveal the task's phase. RoPE swings between checkpoints on all three settings, and these runs do not show why. On the periodic task, a small Transformer with harmonic features reaches the default one's risk with about two orders of magnitude fewer training FLOPs. Most of the default's cost buys no risk there.
