# Transformer

The Transformer is a network for the decide ($f$) step of {doc}`the context learner <context-learner>`. It turns each sample in the context into one token, made from the sample's input and label. The query is the future sample to label: its step $s$ and its input $x$, with no label yet. It gets a token in the same way, with a learned vector, $\star$, in place of the label. The query's token then attends to the context's tokens and to itself. Steps enter only through attention, which rotates each token's vectors by its step. So the Transformer sees the offsets between steps, and reads no time features.[^arms]

(arch-transformer)=
(rope-transformer)=
## Architecture: decide ($f$)

In {ref}`the context learner <the-context-learner>`, perceive ($h$) stores the samples, update beliefs ($u$) sets the context $\mathcal K_{t}$, and learn ($g$) sets the parameters $\theta$. Decide ($f$) is the network below, which turns $\mathcal K_{t}$, $\theta$ and a query into a distribution over labels.

```{image} architectures/transformer.svg
:alt: The Transformer, one block of rotary attention over tokens of x and label
:class: schematic
```

*__Figure 1.__ The Transformer, in the symbols of the equations below. (a) Each sample in the context becomes a token, and so does the query. The figure draws the oldest and the latest of the context's 64. The boxes marked "embed" share their weights. There is one attention block, and only the query's token passes through it. The context's tokens enter it as keys and values. (b) Inside the block: the query's token makes $q$, $k_{s}$ and $v_{s}$, attends to itself and to the context's keys $k_{r}$ and values $v_{r}$, then passes a squared-ReLU feedforward layer, each wrapped by a residual sum. Here $M = 16$, $F = 48$, $P = 1$ and $L = 2$. This is the typical Transformer of [the context-learning page](../experiments/context-learning.md), with 2,658 weights. {class}`prolearn.nn.TorchTransformerClassifier` builds it, with `rope_base="harmonic"` and `rope_stride=3`.*

Decide ($f$) computes the equations below, for one block with one attention head, and one sample per step:

- $s \in \mathbb Z_{>0}$ and $x \in \mathcal X \subseteq \mathbb R^{P}$: the query, which is the step and input of the future sample to label, with $s > t$, the latest step seen
- $\mathcal K_{t}$: a context, the latest $C \in \mathbb Z_{>0}$ samples through step $t$, each $\left(r, x_{r}, y_{r}\right)$ in $\mathbb Z_{>0} \times \mathcal X \times \mathcal Y$, the oldest at step $t_{0}$. The labels $\mathcal Y$ are a finite set of size $L$
- $\theta \in \Theta$: the parameters, for a token width $M \in \mathbb Z_{>0}$ and a feedforward width $F \in \mathbb Z_{>0}$
    - $W_{\mathrm{in}} \in \mathbb R^{M \times P}$: the input weights
    - $E : \mathcal Y \cup \lbrace \star \rbrace \to \mathbb R^{M}$: the label embedding, a lookup table with one learned vector for each label and one for $\star$, which stands for the query's unknown label
    - $\lambda_{\mathrm{res}}$ and $\lambda_{\mathrm{in}}$ in $\mathbb R$: two learned scalars, with sum $\lambda$
    - $W_{Q}, W_{K}, W_{V}, W_{O} \in \mathbb R^{M \times M}$: the query, key, value and output weights
    - $W_{1} \in \mathbb R^{F \times M}$ and $W_{2} \in \mathbb R^{M \times F}$: the feedforward weights
    - $W_{\mathrm{head}} \in \mathbb R^{L \times M}$: the head's weights
- $\mathrm{std} : \mathbb R^{P} \to \mathbb R^{P}$: standardizes each input by its mean and standard deviation over the training samples
- $\mathrm{RMSNorm} : \mathbb R^{M} \to \mathbb R^{M}$: divides a vector by the root of its mean square
- $R : \mathbb R^{M} \times \mathbb Z_{>0} \to \mathbb R^{M}$: the rotary rotation of a vector by a step $r$. It turns each of the vector's 8 pairs of coordinates, at $M = 16$, by the angle $\omega_{j} r$, with one frequency $\omega_{j} = \pi / j$ per pair, for $j = 1, 4, \ldots, 22$

Here $r$ and $r^{\prime}$ run over the context's steps $t_{0}, \ldots, t$ and the query's step $s$:

$$
\begin{array}{rcll}
a_{r} & = & \mathrm{RMSNorm}(W_{\mathrm{in}} \, \mathrm{std}(x_{r}) + E(y_{r})) & r \le t \\
a_{s} & = & \mathrm{RMSNorm}(W_{\mathrm{in}} \, \mathrm{std}(x) + E(\star)) & \\
\bar a_{r} & = & \mathrm{RMSNorm}(\lambda a_{r}) & \\
q & = & 1.2 \, \mathrm{RMSNorm}(R(W_{Q} \bar a_{s}, s)) & \\
k_{r} & = & 1.2 \, \mathrm{RMSNorm}(R(W_{K} \bar a_{r}, r)) & \\
v_{r} & = & W_{V} \bar a_{r} & \\
p_{r} & = & \exp(q^{\top} k_{r} / \sqrt{M}) \, / \, \sum_{r'} \exp(q^{\top} k_{r'} / \sqrt{M}) & \\
b & = & \lambda a_{s} + W_{O} \sum_{r} p_{r} v_{r} & \\
z & = & b + W_{2} \, \mathrm{ReLU}(W_{1} \, \mathrm{RMSNorm}(b))^{2} & \\
c & = & 15 \tanh(W_{\mathrm{head}} \, \mathrm{RMSNorm}(z) / 15) &
\end{array}
$$

Here $c \in \mathbb R^{L}$ holds one score per label, and the softmax turns the scores into probabilities:

$$f(\cdot \mid s, x, \mathcal K_{t}; \theta) = \mathrm{softmax}(c)$$

The weights $p_{r}$ are the usual scaled dot-product attention, with $q$ made from the query's token. The square after the ReLU is elementwise. Rotating $q$ by $s$ and $k_{r}$ by $r$ makes their product depend on the steps only through the offset $s - r$. The frequencies $\omega_{j}$ give periods of 2 to 44 steps. With one block, only the query's token needs an output, and nothing encodes the context's tokens before the query reads them.

[^arms]: The switching experiments run the Transformer at about Pro-MLP's size. Its rotary frequencies are $\pi / j$ for $j = 1, 4, \ldots, 22$, a harmonic ladder like that of Pro-MLP's features.
