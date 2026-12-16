# GRU

The GRU is a recurrent network for {doc}`the context learner <context-learner>`. It thinks by running its recurrence. It reads the context oldest first, one sample at a time, as its input and label. It reads no time features. From the context's last step it ticks on to the query's step, one tick per step, on empty inputs, so any clock it keeps comes from its own state. A head joins its final state and the query's input.

An earlier GRU reached the query by a learned embedding of the query's offset from the context's latest sample, one vector for each offset, in place of the ticks. Figures label it GRU (offset table).

(arch-gru)=
(step-gru)=
## Architecture

The network below runs three steps of {ref}`the context learner <the-context-learner>`, each marked in green. Perceive ($h$) encodes each sample of the context $\mathcal D_{t-C+1:t}$ as $v_{r}$. Think ($u$) updates the state $z_{r}$ in a loop, once per step: first over the context, then on to the query's step with no new data. Decide ($f$) is the head, which turns the last state and the query's input into a distribution over labels. Learn ($g$) sets the parameters $\theta$.

```{image} architectures/gru.svg
:alt: The GRU, unrolled over the context and then over empty inputs to the query step
:class: schematic
```

*__Figure 1.__ The GRU reads the context oldest first, then ticks forward on empty inputs to the query's step, so any clock it keeps lives in its state, $z_{r}$ (blue). Each GRU box is the same two-layer `torch.nn.GRU`, with 16 units a layer. The head, $W_{1}$ to $b_{2}$, has 8 hidden units. The network has 2,802 weights. {class}`prolearn.nn.TorchGRUClassifier` builds it, with `rollout=True`.*

The network computes these equations, for one sample per step. The last column gives the space of each left-hand side:

<!-- step: stepwise_gru.perceive -->
<!-- step: stepwise_gru.recur -->
<!-- step: stepwise_gru.roll -->
<!-- step: stepwise_gru.read -->

$$
\begin{array}{rcll}
v_{r} & = & \mathbb 1[r \le t] \, (\mathrm{std}(x_{r}), e(y_{r})) & \in \mathbb R^{P + L} \\
z_{r} & = & \mathrm{GRU}(z_{r-1}, v_{r}) & \in \mathbb R^{M} \\
h_{1} & = & \mathrm{ReLU}(W_{1} (\bar z_{s}, \mathrm{std}(x)) + b_{1}) & \in \mathbb R^{N} \\
f(\cdot \mid \bar z_{s}, x; \theta) & = & \mathrm{softmax}(W_{2} h_{1} + b_{2}) & \in [0, 1]^{L}
\end{array}
$$

In Figure 1, each arrow carries the value that labels it. The box under each GRU makes $v_{r}$, the GRU makes its state $z_{r}$, and the two boxes above make $h_{1}$ and $f$. Only the top layer of the last state, $\bar z_{s}$, goes up to the head. Here $r$ runs over $t_{0}, \ldots, s$, from $z_{t_{0}-1} = 0$. Every left-hand side is a vector, and $f$ holds one probability per label. The symbols are:

- $P \in \mathbb Z_{>0}$: the number of inputs per sample, so $x$ has $P$ entries. Here $P = 1$
- $L \in \mathbb Z_{>0}$: the number of labels. Here $L = 2$
- $M \in \mathbb Z_{>0}$: the size of the GRU's state, over both layers. Here $M = 32$, which is 16 per layer
- $N \in \mathbb Z_{>0}$: the number of hidden units in the head. Here $N = 8$
- $s \in \mathbb Z_{>0}$ and $x \in \mathcal X \subseteq \mathbb R^{P}$: the query, which is the step and input of the future sample to label, with $s > t$, the latest step seen
- $\mathcal D_{t-C+1:t}$: a context, the latest $C \in \mathbb Z_{>0}$ samples through step $t$, each $\left(r, x_{r}, y_{r}\right)$ in $\mathbb Z_{>0} \times \mathcal X \times \mathcal Y$, the oldest at step $t_{0}$. The labels $\mathcal Y$ are a finite set of $L$ labels
- $\mathrm{GRU} : \mathbb R^{M} \times \mathbb R^{P + L} \to \mathbb R^{M}$: one step of a two-layer GRU, from its state and the step's input to its next state, as given below
- $\bar z_{s} \in \mathbb R^{M / 2}$: the top layer's half of the state $z_{s}$
- $W_{1} \in \mathbb R^{N \times (M / 2 + P)}$, $W_{2} \in \mathbb R^{L \times N}$, $b_{1} \in \mathbb R^{N}$ and $b_{2} \in \mathbb R^{L}$: the head's weights and biases
- $\mathrm{std} : \mathbb R^{P} \to \mathbb R^{P}$: standardizes each input by its mean and standard deviation over the training samples
- $e : \mathcal Y \to \lbrace 0, 1\rbrace^{L}$: the one-hot code of a label
- $\mathbb 1[r \le t]$: 1 for a step $r$ up to $t$, and 0 after it, so every input past the context is zero
- $\theta \in \Theta$: the parameters, which are the GRU's weights and $W_{1}, b_{1}, W_{2}, b_{2}$

**Inside the GRU.** Each layer keeps a state $z \in \mathbb R^{M / 2}$. At each step it reads an input $v$ and replaces $z$ with $z^{\prime}$, a mix of the old state and a new candidate $\tilde z$. The reset gate $\alpha$ sets how much of the old state the candidate reads. The update gate $\beta$ sets how much of the old state stays:

$$
\begin{array}{rcll}
\alpha & = & \sigma(W_{\alpha} (v, z) + b_{\alpha}) & \in (0, 1)^{M / 2} \\
\beta & = & \sigma(W_{\beta} (v, z) + b_{\beta}) & \in (0, 1)^{M / 2} \\
\tilde z & = & \tanh(W_{v} v + b_{v} + \alpha \odot (W_{z} z + b_{z})) & \in (-1, 1)^{M / 2} \\
z^{\prime} & = & \beta \odot z + (1 - \beta) \odot \tilde z & \in \mathbb R^{M / 2}
\end{array}
$$

Here $\sigma$ is the logistic function and $\odot$ multiplies entry by entry. The first layer's input is $v_{r} \in \mathbb R^{P + L}$. The second's is the first's new state, in $\mathbb R^{M / 2}$. Each layer has its own weights, and both use the same ones at every step.

```{image} architectures/gru_layer.svg
:alt: One GRU layer, whose two gates and candidate state make its new state
:class: schematic
```

*__Figure 2.__ One layer of a GRU box in Figure 1, at one step. The input $v$ and the old state $z$ make both gates and the candidate, and the update gate mixes $z$ with the candidate.*

**Empty steps.** A sample's input always holds a 1, from its label's code: with two labels, $e(y)$ is (1, 0) or (0, 1). An empty step's input is all zeros, so the GRU can tell the two apart. A query at offset $\Delta$ reads $z_{t+\Delta}$, which does not depend on its input. So one roll forward per context, to its farthest query, serves all its queries, in training and in prediction. The roll forward feeds empty inputs, though the future's inputs are known at prediction, so each query's prediction stays independent of the others.
