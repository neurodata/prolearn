# GRU

The GRU is a recurrent network that fills the predictive distribution $f$ of {doc}`the context learner <context-learner>`. It reads the context oldest first, one sample at a time, as its input and label. It reads no time features. From the context's last step it ticks on to the query's step, one tick per step, on empty inputs, so any clock it keeps comes from its own state. A head joins its final state and the query's input.

An earlier GRU reached the query by a learned embedding of the query's offset from the context's latest sample, one vector for each of the $H$ offsets, in place of the ticks. Figures label it GRU (offset table).

The symbols below are the GRU's own. The rest are in the context learners section of {doc}`the notation <notation>`.

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $P \in \mathbb Z_{>0}$ | the input's width, with $\mathcal X \subseteq \mathbb R^{P}$ |
| $\mathcal V$ | step inputs, the set $\mathbb R^{P} \times \lbrace 0, 1\rbrace^{L}$ |
| $v_{r} \in \mathcal V$ | the input of step $r$ |
| $v^{\varnothing} \in \mathcal V$ | the empty input, all zeros. Its label block is zero, and no one-hot label is, so the cell can tell an empty step from a sample |
| $z_{r} \in \mathbb R^{M}$ | the cell's state after step $r$ |
| $\gamma$ | the GRU cell, from $\mathbb R^{M} \times \mathcal V \times \Theta^{c}$ to $\mathbb R^{M}$ |
| $\Theta^{c}$ | the cell's parameter space, with $\Theta = \Theta^{c} \times \Theta^{h}$ |
```

(step-gru)=
## Algorithm: the GRU's predictive distribution

The GRU reaches each query by ticking on through the steps up to the query's step. It fills only $f$: perceive ($h$), infer ($u$) and learn ($g$) run as in {doc}`the context learner <context-learner>`, with the same losses. It assumes one sample per step.

**Input:**

- $s$ and $x$: a query's step and input, with $s > t$
- $\mathcal K_{t}$: a context, the latest $C$ samples through step $t$, the oldest at step $t_{0}$
- $\theta = (\theta^{c}, \theta^{h})$: the cell's and the head's parameters

**Output:** the distribution $f(\cdot \mid s, x, \mathcal K_{t}; \theta)$ in $\mathcal P(\mathcal Y)$

<!-- step: stepwise_gru.embed -->
<!-- step: stepwise_gru.recur -->
<!-- step: stepwise_gru.roll -->
<!-- step: stepwise_gru.read -->

1. **embed:** $v_{r} = (x_{r}, e(y_{r}))$ for $r = t_{0}, \ldots, t$
2. **recur:** $z_{r} = \gamma(z_{r-1}, v_{r}; \theta^{c})$ for $r = t_{0}, \ldots, t$, from $z_{t_{0}-1} = 0$
3. **roll forward:** $z_{r} = \gamma(z_{r-1}, v^{\varnothing}; \theta^{c})$ for $r = t + 1, \ldots, s$
4. **read out:** $f(\cdot \mid s, x, \mathcal K_{t}; \theta)$ is the softmax of $\eta(z_{s}, x; \theta^{h})$, where the head $\eta$ reads the state and the query's input

A query at offset $\Delta$ reads $z_{t+\Delta}$, which does not depend on its input. So one roll forward per context, to its farthest query, serves all its queries, in training and in prediction. The roll forward feeds empty inputs, though the future's inputs are known at prediction, so each query's prediction stays independent of the others.

**Code.** {class}`prolearn.nn.TorchGRUClassifier` with `rollout=True`. The comments `# step: stepwise_gru.embed`, `# step: stepwise_gru.recur`, `# step: stepwise_gru.roll` and `# step: stepwise_gru.read` mark the steps.

(arch-gru)=
## Architecture

```{image} architectures/gru.svg
:alt: The GRU, unrolled over the context and then over empty inputs to the query step
:class: schematic
```

*__Figure 1.__ The GRU reads the context oldest first, then ticks forward on empty inputs to the query's step, so any clock it keeps lives in its state. (a) Each input joins the standardized $x$ and the one-hot label, and the empty input is all zeros. The cell $\gamma$ is two stacked GRU layers of 16, which carry their states across steps (blue). The head joins the top state at the query's step with the query's standardized $x$. (b) One GRU layer, as `torch.nn.GRU` computes it. It has 2,802 weights. {class}`prolearn.nn.TorchGRUClassifier` builds it.*
