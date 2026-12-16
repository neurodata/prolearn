# GRU

The GRU is a recurrent network for {doc}`the context agent <context-learner>`. It thinks by running the same network many times, in two parts:

1. **Read the context.** The GRU runs once per context sample, oldest first, on the sample's input and label.
2. **Tick through the horizon.** The GRU runs once per step from the context's last step $t$ to the farthest query's, on empty inputs. We call each of these runs a tick.

One pass serves every query. A head joins the state at a query's own step $s$, after $s - t$ ticks, and the query's input. Once the stream has passed $N_{\mathrm{c}}$ steps, predicting the next $T_{\mathrm{h}}$ steps takes $N_{\mathrm{c}} + T_{\mathrm{h}}$ runs, where $N_{\mathrm{c}}$ is the context length (here 64) and $T_{\mathrm{h}}$ is the horizon. Before then the context is shorter, so it takes fewer. When a new sample arrives, the GRU starts again from a zero state and reads its latest $N_{\mathrm{c}}$ samples. It reads no time features, so any clock it keeps comes from its own state.

An earlier GRU reached the query by a learned embedding of the query's offset from the context's latest sample, one vector for each offset, in place of the ticks. Figures label it GRU (offset table).

(arch-gru)=
(step-gru)=
## Architecture

The network below runs three steps of {ref}`the context agent <the-context-learner>`, each bracketed in green. Perceive ($h$) encodes each sample of the context $\mathcal D_{t-N_{\mathrm{c}}+1:t}$ as $v_{r}$. Think ($g$) is the GRU. Its state $z_{r}$ is the internal representation, which each run updates. So for a query at step $s$ it thinks $K_{s} = s - t_{0} + 1$ times, where $t_{0}$ is the context's first step: $t - t_{0} + 1$ times over the context, then $s - t$ ticks. Decide ($f$) is the head, which turns the state at step $s$ and the query's input into a distribution over labels. Learn ($u$) sets the parameters $\theta$.

```{image} architectures/gru.svg
:alt: The GRU, run once per context sample and then once per step ahead, on empty inputs, through the horizon
:class: schematic
```

*The GRU over time, with its runs counted in blue, for one sample per step. The context holds $N_{\mathrm{c}}$ samples (here 64), and the horizon is $T_{\mathrm{h}}$ steps. A query at step $s$ reads the state there, and the pass runs on for later queries. Each run passes its state, $z_{r}$, to the next. Each GRU box is the same two-layer `torch.nn.GRU`, with 16 units a layer. The head, $W_{1}$ to $c_{2}$, has 8 hidden units. The network has 2,802 weights. {class}`prolearn.nn.TorchGRUClassifier` builds it, with `rollout=True`.*

For a query with input $x_{s}$ at step $s > t$, where $t$ is the latest step seen, the network computes these equations, for one sample per step:

<!-- step: stepwise_gru.perceive -->
<!-- step: stepwise_gru.recur -->
<!-- step: stepwise_gru.roll -->
<!-- step: stepwise_gru.read -->

$$
\begin{array}{rcll}
v_{r} & = & \mathbb 1[r \le t] \, (\mathrm{std}(x_{r}), e(y_{r})) & \in \mathbb R^{D_{x} + D_{y}} \\
z_{r} & = & \mathrm{GRU}(z_{r-1}, v_{r}) & \in \mathbb R^{D_{z}} \\
f(\cdot \mid \bar z_{s}, x_{s}; \theta) & = & \mathrm{softmax}(W_{2} \, \mathrm{ReLU}(W_{1} (\bar z_{s}, \mathrm{std}(x_{s})) + c_{1}) + c_{2}) & \in [0, 1]^{D_{y}}
\end{array}
$$

where $D_{x}$ is the # of inputs per sample (here 1), $D_{y}$ is the # of labels (here 2), and $D_{z}$ is the # of GRU units over all $L$ layers (here 32 over 2).

Here $r$ runs from the context's first step, $t_{0}$, to the query's step $s$, and the state starts at $z_{t_{0}-1} = 0$. Past the context, $\mathbb 1[r \le t]$ is 0, so every input is zero. $\mathrm{std}$ standardizes each input by its mean and standard deviation over the training samples, and $e$ is the one-hot code of a label. $\bar z_{s}$ is the top layer's half of the state, 16 of its 32 units. The parameters $\theta$ are the weights $W$ and biases $c$, and the GRU's own, given below.

Each box in the schematic holds the right-hand side of its equation, and the arrow out of it carries the left-hand side. The last box computes $f$ and takes its most probable label, $\hat y_{s}$.

**Inside the GRU.** Each layer keeps a state $z \in \mathbb R^{D_{z} / L}$. At each step it reads an input $v$ and replaces $z$ with $z^{\prime}$, a mix of the old state and a new candidate $\tilde z$. The reset gate $\alpha$ sets how much of the old state the candidate reads. The update gate $\beta$ sets how much of the old state stays:

$$
\begin{array}{rcll}
\alpha & = & \sigma(W_{\alpha} (v, z) + c_{\alpha}) & \in (0, 1)^{D_{z} / L} \\
\beta & = & \sigma(W_{\beta} (v, z) + c_{\beta}) & \in (0, 1)^{D_{z} / L} \\
\tilde z & = & \tanh(W_{v} v + c_{v} + \alpha \odot (W_{z} z + c_{z})) & \in (-1, 1)^{D_{z} / L} \\
z^{\prime} & = & \beta \odot z + (1 - \beta) \odot \tilde z & \in \mathbb R^{D_{z} / L}
\end{array}
$$

Here $\sigma$ is the logistic function and $\odot$ multiplies entry by entry. The first layer's input is $v_{r} \in \mathbb R^{D_{x} + D_{y}}$. The second's is the first's new state, in $\mathbb R^{D_{z} / L}$. Each layer has its own weights, and both use the same ones at every step.

```{image} architectures/gru_layer.svg
:alt: One GRU layer, whose two gates and candidate state make its new state
:class: schematic
```

*One layer of one GRU box above, at one step. The input $v$ and the old state $z$ make both gates and the candidate, and the update gate mixes $z$ with the candidate.*

**Empty steps.** A sample's input always holds a 1, from its label's code: with two labels, $e(y)$ is (1, 0) or (0, 1). An empty step's input is all zeros, so the GRU can tell the two apart. A query at offset $\Delta$ reads $z_{t+\Delta}$, which does not depend on its input. So one roll forward per context, to its farthest query, serves all its queries, in training and in prediction. The roll forward feeds empty inputs, though the future's inputs are known at prediction, so each query's prediction stays independent of the others.
