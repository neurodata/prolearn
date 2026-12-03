# Context learners

A [context learner](../algorithms/transformer.md) keeps the latest $C$ samples as a context, and its prediction reads that context with the query. The Transformer and the GRU supply it here, batch and online. Pro- arms read harmonic time features, RoPE- arms read the step through rotary attention, and O marks an online learner. Each figure sets them beside the MLPs of the same mode. The settings are those of [the switching task](periodic-sampling.md) and [steep drift](linear-drift-steep.md), with 3 seeds.

## The switching task

![Prospective risk over time on the Poisson switching task, for the batch context learners and the batch MLPs](figures/periodic-poisson-context-batch-risk.svg)

_**Figure 1.** With time features, the batch Transformers reach the Bayes risk, as Pro-MLP does. Without time, TF and GRU stay at chance._

![Prospective risk over time on the Poisson switching task, for the online context learners and the online MLPs](figures/periodic-poisson-context-online-risk.svg)

_**Figure 2.** Online, the Transformers with time end near Pro-OMLP._

Over the last quarter, RoPE-TF averages 0.012 and Pro-TF 0.016, against Pro-MLP's 0.028. Pro-TF spends about 2,600 times Pro-MLP's training FLOPs ([batch](figures/periodic-poisson-context-batch-flops.svg), [online](figures/periodic-poisson-context-online-flops.svg)).

## Steep drift

![Prospective risk over time on steep drift, for the batch context learners and the batch MLPs](figures/linear-drift-steep-context-batch-risk.svg)

_**Figure 3.** Monomials forecast the drift for the Transformer as for the MLP, and harmonic features fail for both. GRU reaches 0._

![Prospective risk over time on steep drift, for the online context learners and the online MLPs](figures/linear-drift-steep-context-online-risk.svg)

_**Figure 4.** Online, only Pro-OMLP (monomial) forecasts the drift._

Over the last quarter, Pro-TF (monomial) averages 0.080, against Pro-MLP (monomial)'s 0.070. TF, without time, averages 0.204. RoPE-TF swings between the Bayes risk and chance from checkpoint to checkpoint, and these runs do not show why. Pro-TF (monomial) spends about 130 times Pro-MLP (monomial)'s training FLOPs ([batch](figures/linear-drift-steep-context-batch-flops.svg), [online](figures/linear-drift-steep-context-online-flops.svg)).

GRU reads each query's offset from the latest step in its context, through a learned embedding that TF lacks. With every offset set to 1, its error on the same futures rises from 0 to 0.37. So the offsets carry its result. Whether to keep them is #182.

TF and Pro-TF (monomial) also ran one seed on Metal, in `docs/experiments/devices/linear-drift-steep-metal.json`. Metal trained in about half the CPU's time.

## Size and context

The default Transformer has about 100,000 weights, and Pro-MLP 2,786. The small Transformer has `d_model` 16, 2 heads, one block, a feedforward of 32 and a context of 8. With harmonic features it has 2,946 weights. RoPE-TF (small, context 64) restores the default context. These arms ran on the switching task with one sample per step, and on steep drift (#180).

![Prospective risk over time on the switching task with one sample per step, for the small Transformers, the MLPs and the default Transformers](figures/periodic-single-small-tf-risk.svg)

_**Figure 5.** With harmonic features, a Transformer of Pro-MLP's size reaches the Bayes risk. With rotary steps it does not, even with a context of 64._

![Prospective risk against cumulative training FLOPs on the switching task with one sample per step, for the small Transformers](figures/periodic-single-small-tf-flops.svg)

_**Figure 6.** Pro-TF (small) needs 35 to 61 times Pro-MLP's training FLOPs, against about 1,800 times for Pro-TF._

![Prospective risk over time on steep drift, for the small Transformers, the MLPs and the default Transformers](figures/linear-drift-steep-small-tf-risk.svg)

_**Figure 7.** On drift, the small Transformers end where the default ones do._

![Prospective risk against cumulative training FLOPs on steep drift, for the small Transformers](figures/linear-drift-steep-small-tf-flops.svg)

_**Figure 8.** They get there with hundreds of times fewer training FLOPs._

Over the last quarter, Pro-TF (small) has risk 0.006, 0.018 and 0.002 on seeds 0 to 2, below Pro-MLP on every seed. RoPE-TF (small) stays near chance, at 0.460. With one sample per step, its context of 8 spans fewer steps than the 10 between switches. With a context of 64 it averages 0.270, against 0.006 for RoPE-TF. So the context accounts for part of the gap, and the size for the rest.

Matching Pro-MLP's weights cuts the Transformer's training FLOPs about a hundredfold, but not to Pro-MLP's. Weight count alone does not explain the gap.
