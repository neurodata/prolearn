# GRU

The GRU is a recurrent network for {doc}`the context agent <context-learner>`. It thinks by running its recurrence. It reads the context oldest first, one sample at a time, as its input and label. It reads no time features. From the context's last step it ticks on to the query's step, one tick per step, on empty inputs, so any clock it keeps comes from its own state. A head joins its final state and the query's input.

An earlier GRU reached the query by a learned embedding of the query's offset from the context's latest sample, one vector for each offset, in place of the ticks. Figures label it GRU (offset table).

(arch-gru)=
(step-gru)=
## Architecture

The network below runs three steps of {ref}`the context agent <the-context-learner>`, each bracketed in green. Perceive ($h$) encodes each sample of the context $\mathcal D_{t-C+1:t}$ as $v_{r}$. Think ($u$) is the GRU. Its state $b_{r}$ holds the beliefs, and it updates them once per step: first over the context, then on to the query's step with no new data. So it thinks $K_{s} = s - t_{0} + 1$ times, where $t_{0}$ is the context's first step. Decide ($f$) is the head, which turns the last state and the query's input into a distribution over labels. Learn ($g$) sets the parameters $\theta$.

```{image} architectures/gru.svg
:alt: The GRU, unrolled over the context and then over empty inputs to the query step
:class: schematic
```

*The GRU reads the context oldest first, then ticks forward on empty inputs to the query's step, so any clock it keeps lives in its state, $b_{r}$ (blue). Each GRU box is the same two-layer `torch.nn.GRU`, with 16 units a layer. The head, $W_{1}$ to $c_{2}$, has 8 hidden units. The network has 2,802 weights. {class}`prolearn.nn.TorchGRUClassifier` builds it, with `rollout=True`.*

For a query with input $x_{s}$ at step $s > t$, where $t$ is the latest step seen, the network computes these equations, for one sample per step:

<!-- step: stepwise_gru.perceive -->
<!-- step: stepwise_gru.recur -->
<!-- step: stepwise_gru.roll -->
<!-- step: stepwise_gru.read -->

$$
\begin{array}{rcll}
v_{r} & = & \mathbb 1[r \le t] \, (\mathrm{std}(x_{r}), e(y_{r})) & \in \mathbb R^{P + L} \\
& & \rlap{\text{where } P \text{ is the \# of inputs per sample (here 1)}} & \\
& & \rlap{\text{and } L \text{ is the \# of labels (here 2)}} & \\
b_{r} & = & \mathrm{GRU}(b_{r-1}, v_{r}) & \in \mathbb R^{M} \\
& & \rlap{\text{where } M \text{ is the \# of GRU units (here 32)}} & \\
a & = & \mathrm{ReLU}(W_{1} (\bar b_{s}, \mathrm{std}(x_{s})) + c_{1}) & \in \mathbb R^{N} \\
& & \rlap{\text{where } N \text{ is the \# of head units (here 8)}} & \\
f(\cdot \mid \bar b_{s}, x_{s}; \theta) & = & \mathrm{softmax}(W_{2} a + c_{2}) & \in [0, 1]^{L}
\end{array}
$$

Here $r$ runs from the context's first step, $t_{0}$, to the query's step $s$, and the state starts at $b_{t_{0}-1} = 0$. Past the context, $\mathbb 1[r \le t]$ is 0, so every input is zero. $\mathrm{std}$ standardizes each input by its mean and standard deviation over the training samples, and $e$ is the one-hot code of a label. $\bar b_{s}$ is the top layer's half of the state, 16 of its 32 units. The parameters $\theta$ are the weights $W$ and biases $c$, and the GRU's own, given below.

Each box in the schematic holds the right-hand side of its equation, and the arrow out of it carries the left-hand side. The last box computes $f$ and takes its most probable label, $\hat y_{s}$.

**Inside the GRU.** Each layer keeps a state $b \in \mathbb R^{M / 2}$. At each step it reads an input $v$ and replaces $b$ with $b^{\prime}$, a mix of the old state and a new candidate $\tilde b$. The reset gate $\alpha$ sets how much of the old state the candidate reads. The update gate $\beta$ sets how much of the old state stays:

$$
\begin{array}{rcll}
\alpha & = & \sigma(W_{\alpha} (v, b) + c_{\alpha}) & \in (0, 1)^{M / 2} \\
\beta & = & \sigma(W_{\beta} (v, b) + c_{\beta}) & \in (0, 1)^{M / 2} \\
\tilde b & = & \tanh(W_{v} v + c_{v} + \alpha \odot (W_{b} b + c_{b})) & \in (-1, 1)^{M / 2} \\
b^{\prime} & = & \beta \odot b + (1 - \beta) \odot \tilde b & \in \mathbb R^{M / 2}
\end{array}
$$

Here $\sigma$ is the logistic function and $\odot$ multiplies entry by entry. The first layer's input is $v_{r} \in \mathbb R^{P + L}$. The second's is the first's new state, in $\mathbb R^{M / 2}$. Each layer has its own weights, and both use the same ones at every step.

```{image} architectures/gru_layer.svg
:alt: One GRU layer, whose two gates and candidate state make its new state
:class: schematic
```

*One layer of one GRU box above, at one step. The input $v$ and the old state $b$ make both gates and the candidate, and the update gate mixes $b$ with the candidate.*

**Empty steps.** A sample's input always holds a 1, from its label's code: with two labels, $e(y)$ is (1, 0) or (0, 1). An empty step's input is all zeros, so the GRU can tell the two apart. A query at offset $\Delta$ reads $b_{t+\Delta}$, which does not depend on its input. So one roll forward per context, to its farthest query, serves all its queries, in training and in prediction. The roll forward feeds empty inputs, though the future's inputs are known at prediction, so each query's prediction stays independent of the others.
