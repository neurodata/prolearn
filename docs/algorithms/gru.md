# GRU

The GRU is a recurrent network that fills the predictive distribution $f$ of {doc}`the context learner <context-learner>`. It reads the context oldest first, one sample at a time, as its input and label. It reads no time features. From the context's last step it ticks on to the query's step, one tick per step, on empty inputs, so any clock it keeps comes from its own state. A head joins its final state and the query's input.

An earlier GRU reached the query by a learned embedding of the query's offset from the context's latest sample, one vector for each of the $H$ offsets, in place of the ticks. Figures label it GRU (offset table).

The symbols below are the GRU's own. The rest are {ref}`the context learner's <context-notation>` or on {doc}`the notation page <notation>`.

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $\mathcal V = \mathbb R^{P} \times \lbrace 0, 1\rbrace^{L}$ | step inputs |
| $v_{r} \in \mathcal V$ | the input of step $r$ |
| $v^{\varnothing} \in \mathcal V$ | the empty input, all zeros. Its label block is zero, and no one-hot label is, so the cell can tell an empty step from a sample |
| $z_{r} \in \mathbb R^{M}$ | the cell's state after step $r$ |
| $\gamma : \mathbb R^{M} \times \mathcal V \times \Theta^{c} \to \mathbb R^{M}$ | the GRU cell |
| $\eta : \mathbb R^{M} \times \mathcal X \times \Theta^{h} \to \mathbb R^{L}$ | the head, which returns the query's logits from the state and the query's input |
| $\Theta^{c}$, $\Theta^{h}$ | the cell's and the head's parameter spaces, with $\Theta = \Theta^{c} \times \Theta^{h}$ |
```

(step-gru)=
## Algorithm: the GRU's predictive distribution

The GRU reaches each query by ticking on through the steps up to the query's step. It fills only $f$: perceive ($h$), infer ($u$) and learn ($g$) run as in {doc}`the context learner <context-learner>`, with the same losses. It assumes one sample per step.

**Input:**

- $s \in \mathbb Z_{>0}$ and $x \in \mathcal X$: a query's step and input, with $s > t$
- $\mathcal K_{t} \in \mathcal T^{\ast}$: a context, the latest $C$ samples through step $t$, the oldest at step $t_{0}$
- $\theta = (\theta^{c}, \theta^{h}) \in \Theta$: the cell's and the head's parameters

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

The figure's symbols, with $P = 1$ input and $L = 2$ labels:

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $\mathrm{std} : \mathbb R \to \mathbb R$ | subtracts the training inputs' mean and divides by their standard deviation |
| $v_{r}, v^{\varnothing} \in \mathbb R^{3}$ | the input of step $r$, and the empty input |
| $z_{r}^{(1)}, z_{r}^{(2)} \in \mathbb R^{16}$ | the two layers' states. Together they are the cell's state $z_{r}$, so $M = 32$. The head reads $z_{s}^{(2)}$ alone |
| $W_{1} \in \mathbb R^{8 \times 17}$, $b_{1} \in \mathbb R^{8}$ | weights and bias of the head's hidden layer |
| $W_{2} \in \mathbb R^{2 \times 8}$, $b_{2} \in \mathbb R^{2}$ | weights and bias of the head's output layer |
| $\rho_{r}, u_{r} \in (0, 1)^{16}$ | one layer's reset gate and update gate |
| $\tilde z_{r} \in (-1, 1)^{16}$ | one layer's candidate state. In (b), $z_{r}$ is that layer's state alone |
| $W_{\rho}, W_{u}, W_{\tilde z} \in \mathbb R^{16 \times 3}$ | weights on the layer's input. In layer 2 the input is $z_{r}^{(1)}$, so they are in $\mathbb R^{16 \times 16}$ |
| $U_{\rho}, U_{u}, U_{\tilde z} \in \mathbb R^{16 \times 16}$ | weights on the layer's last state. Each $W$ and each $U$ adds a bias in $\mathbb R^{16}$, not drawn |
| $\odot : \mathbb R^{16} \times \mathbb R^{16} \to \mathbb R^{16}$ | elementwise product |
```
