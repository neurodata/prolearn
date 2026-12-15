# GRU

The GRU is a recurrent network that fills the predictive distribution $f$ of {doc}`the context learner <context-learner>`. It reads the context oldest first, one sample at a time, as its input and label. It reads no time features. From the context's last step it ticks on to the query's step, one tick per step, on empty inputs, so any clock it keeps comes from its own state. A head joins its final state and the query's input.

An earlier GRU reached the query by a learned embedding of the query's offset from the context's latest sample, one vector for each offset, in place of the ticks. Figures label it GRU (offset table).

(step-gru)=
## Algorithm: the GRU's predictive distribution

The GRU reaches each query by ticking on through the steps up to the query's step. It fills only $f$: perceive ($h$), infer ($u$) and learn ($g$) run as in {doc}`the context learner <context-learner>`, with the same losses. It assumes one sample per step.

**Input:**

- $s \in \mathbb Z_{>0}$ and $x \in \mathcal X \subseteq \mathbb R^{P}$: a query's step and input, with $s > t$, the latest step seen
- $\mathcal K_{t}$: a context, the latest $C \in \mathbb Z_{>0}$ samples through step $t$, each $\left(r, x_{r}, y_{r}\right)$ in $\mathbb Z_{>0} \times \mathcal X \times \mathcal Y$, the oldest at step $t_{0}$. The labels $\mathcal Y$ are a finite set of size $L$
- $\gamma : \mathbb R^{M} \times \mathbb R^{P + L} \times \Theta^{c}$ $\to \mathbb R^{M}$: the GRU cell, which takes its state, of size $M \in \mathbb Z_{>0}$, and a step's input to its next state
- $\eta : \mathbb R^{M} \times \mathbb R^{P} \times \Theta^{h}$ $\to \mathbb R^{L}$: the head, which takes the state and the query's input to its logits
- $\mathrm{std} : \mathbb R^{P} \to \mathbb R^{P}$: standardizes each input by its mean and standard deviation over the training samples
- $e : \mathcal Y \to \lbrace 0, 1\rbrace^{L}$: the one-hot code of a label
- $\theta = (\theta^{c}, \theta^{h}) \in \Theta$: the cell's and the head's parameters, with $\Theta = \Theta^{c} \times \Theta^{h}$

**Output:** the distribution $f(\cdot \mid s, x, \mathcal K_{t}; \theta)$ in $\mathcal P(\mathcal Y)$

<!-- step: stepwise_gru.embed -->
<!-- step: stepwise_gru.recur -->
<!-- step: stepwise_gru.roll -->
<!-- step: stepwise_gru.read -->

1. **embed:** $v_{r} = (\mathrm{std}(x_{r}), e(y_{r}))$ for $r = t_{0}, \ldots, t$
2. **recur:** $z_{r} = \gamma(z_{r-1}, v_{r}; \theta^{c})$ for $r = t_{0}, \ldots, t$, from $z_{t_{0}-1} = 0$
3. **roll forward:** $z_{r} = \gamma(z_{r-1}, v^{\varnothing}; \theta^{c})$ for $r = t + 1, \ldots, s$, with $v^{\varnothing} = 0$ the empty input. No one-hot code is zero, so the cell can tell an empty step from a sample
4. **read out:** $f(\cdot \mid s, x, \mathcal K_{t}; \theta)$ is the softmax of $\eta(z_{s}, \mathrm{std}(x); \theta^{h})$

A query at offset $\Delta$ reads $z_{t+\Delta}$, which does not depend on its input. So one roll forward per context, to its farthest query, serves all its queries, in training and in prediction. The roll forward feeds empty inputs, though the future's inputs are known at prediction, so each query's prediction stays independent of the others.

**Code.** {class}`prolearn.nn.TorchGRUClassifier` with `rollout=True`. The comments `# step: stepwise_gru.embed`, `# step: stepwise_gru.recur`, `# step: stepwise_gru.roll` and `# step: stepwise_gru.read` mark the steps.

(arch-gru)=
## Architecture

```{image} architectures/gru.svg
:alt: The GRU, unrolled over the context and then over empty inputs to the query step
:class: schematic
```

*__Figure 1.__ The GRU reads the context oldest first, then ticks forward on empty inputs to the query's step, so any clock it keeps lives in its state, $z_{r}$ (blue). The cell $\gamma$ is a standard two-layer GRU, `torch.nn.GRU`, with 16 units a layer, so $M = 32$. The head $\eta$ reads the top layer's half of $z_{s}$ and the query's standardized $x$. Here $P = 1$ and $L = 2$. It has 2,802 weights. {class}`prolearn.nn.TorchGRUClassifier` builds it.*
