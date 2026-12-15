# GRU

The GRU is a recurrent network that fills the predictive distribution $f$ of {doc}`the context learner <context-learner>`. It reads the context oldest first, one sample at a time, as its input and label. It reads no time features. From the context's last step it ticks on to the query's step, one tick per step, on empty inputs, so any clock it keeps comes from its own state. A head joins its final state and the query's input.

An earlier GRU reached the query by a learned embedding of the query's offset from the context's latest sample, one vector for each offset, in place of the ticks. Figures label it GRU (offset table).

(arch-gru)=
(step-gru)=
## Architecture: $f$

The {ref}`context learner's <the-context-learner>` decide ($f$) step calls this network.

```{image} architectures/gru.svg
:alt: The GRU, unrolled over the context and then over empty inputs to the query step
:class: schematic
```

*__Figure 1.__ The GRU reads the context oldest first, then ticks forward on empty inputs to the query's step, so any clock it keeps lives in its state, $z_{r}$ (blue). The cell $\gamma$ is a standard two-layer GRU, `torch.nn.GRU`, with 16 units a layer, so $M = 32$. The head, $W_{1}$ to $b_{2}$, has 8 hidden units. Here $P = 1$ and $L = 2$. It has 2,802 weights. {class}`prolearn.nn.TorchGRUClassifier` builds it, with `rollout=True`.*

The equations give $f$ for one sample per step. {doc}`The context learner <context-learner>` gives the rest: how it perceives, updates its beliefs and learns.

- $s \in \mathbb Z_{>0}$ and $x \in \mathcal X \subseteq \mathbb R^{P}$: a query's step and input, with $s > t$, the latest step seen
- $\mathcal K_{t}$: a context, the latest $C \in \mathbb Z_{>0}$ samples through step $t$, each $\left(r, x_{r}, y_{r}\right)$ in $\mathbb Z_{>0} \times \mathcal X \times \mathcal Y$, the oldest at step $t_{0}$. The labels $\mathcal Y$ are a finite set of size $L$
- $\gamma : \mathbb R^{M} \times \mathbb R^{P + L} \times \Theta^{c}$ $\to \mathbb R^{M}$: the GRU cell, which takes its state, of size $M \in \mathbb Z_{>0}$, and a step's input to its next state
- $\bar z_{s} \in \mathbb R^{M / 2}$: the top layer's half of the state $z_{s}$
- $W_{1} \in \mathbb R^{N \times (M / 2 + P)}$, $W_{2} \in \mathbb R^{L \times N}$, $b_{1} \in \mathbb R^{N}$ and $b_{2} \in \mathbb R^{L}$: the head's weights and biases, with $N \in \mathbb Z_{>0}$ hidden units
- $\mathrm{std} : \mathbb R^{P} \to \mathbb R^{P}$: standardizes each input by its mean and standard deviation over the training samples
- $e : \mathcal Y \to \lbrace 0, 1\rbrace^{L}$: the one-hot code of a label
- $\theta = \left(\theta^{c}, W_{1}, b_{1}, W_{2}, b_{2}\right) \in \Theta$: the parameters, with $\theta^{c} \in \Theta^{c}$ the cell's

Here $r$ runs over $t_{0}, \ldots, s$, from $z_{t_{0}-1} = 0$:

<!-- step: stepwise_gru.embed -->
<!-- step: stepwise_gru.recur -->
<!-- step: stepwise_gru.roll -->
<!-- step: stepwise_gru.read -->

$$
\begin{array}{rcll}
v_{r} & = & (\mathrm{std}(x_{r}), e(y_{r})) & r \le t \\
v_{r} & = & 0 & r > t \\
z_{r} & = & \gamma(z_{r-1}, v_{r}; \theta^{c}) & \\
c & = & W_{2} \, \mathrm{ReLU}(W_{1} (\bar z_{s}, \mathrm{std}(x)) + b_{1}) + b_{2} &
\end{array}
$$

$$f(\cdot \mid s, x, \mathcal K_{t}; \theta) = \mathrm{softmax}(c)$$

No one-hot code is zero, so the cell can tell an empty step from a sample. A query at offset $\Delta$ reads $z_{t+\Delta}$, which does not depend on its input. So one roll forward per context, to its farthest query, serves all its queries, in training and in prediction. The roll forward feeds empty inputs, though the future's inputs are known at prediction, so each query's prediction stays independent of the others.
