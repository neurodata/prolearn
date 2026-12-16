# Transformer

The Transformer is a network for {doc}`the context agent <context-learner>`. It works in two parts:

1. **Make the tokens (perceive).** Each sample in the context becomes one token, made from its input and label. The query is the future sample to label, with its step $s$ and its input $x_{s}$ but no label yet. It becomes a token in the same way, with $\star$ in place of the label. No token depends on another, so all are made at once.
2. **Attend, once (think).** The query's token is compared with each of the context's tokens and with itself. Each comparison gives a weight, and the block averages the tokens' values with those weights.

One pass serves every query. Once the stream has passed $N_{\mathrm{c}}$ steps, predicting the next $T_{\mathrm{h}}$ steps takes $N_{\mathrm{c}} + T_{\mathrm{h}}$ tokens, where $N_{\mathrm{c}}$ is the context length (here 64) and $T_{\mathrm{h}}$ is the horizon. Each query makes $N_{\mathrm{c}} + 1$ comparisons, however far ahead it is. The queries never read each other, so each prediction stays independent of the others. {doc}`The GRU <gru>`, by contrast, runs once more for each step ahead. Early in a stream the context is shorter, so there are fewer tokens. Steps enter only through attention, which rotates each token's vectors by its step. So the Transformer sees the offsets between steps, and reads no time features.

(arch-transformer)=
(rope-transformer)=
## Architecture

The network below runs three steps of {ref}`the context agent <the-context-learner>`, each bracketed in green. Perceive ($h$) maps each sample of the context $\mathcal D_{t-N_{\mathrm{c}}+1:t}$, and the query, to a token $z_{r}$, with the same learned weights for each. The tokens are the internal representation. Think ($g$) is the attention block, which updates the query's token from the context's tokens and from itself. There is one block, so it thinks once, $K_{s} = 1$. Decide ($f$) is the head, which turns the result, $z_{s}^{\prime}$, into a distribution over labels. Learn ($u$) sets the parameters $\theta$.

```{image} architectures/transformer.svg
:alt: The Transformer, which turns each sample and the query into a token and passes them to one attention block
:class: schematic
```

*The network, with its tokens counted in blue, for one sample per step. The context holds $N_{\mathrm{c}}$ samples (here 64), and the horizon is $T_{\mathrm{h}}$ steps. The one query drawn, at step $s$, stands for all $T_{\mathrm{h}}$. Each box in the bottom row turns one sample's input and label into its token, $z_{r}$. The query has $\star$ in place of a label. The network has 2,658 weights. {class}`prolearn.nn.TorchTransformerClassifier` builds it, with `rope_base="harmonic"` and `rope_stride=3`.*

For a query with input $x_{s}$ at step $s > t$, where $t$ is the latest step seen, the network computes these equations, for one sample per step and one block with one attention head:

$$
\begin{array}{rcll}
z_{r} & = & \mathrm{RMSNorm}(W_{\mathrm{in}} \, \mathrm{std}(x_{r}) + W_{y} \, e(y_{r})) & \in \mathbb R^{D_{z}} \\
f(\cdot \mid z_{s}^{\prime}; \theta) & = & \mathrm{softmax}(15 \tanh(W_{\mathrm{head}} \, \mathrm{RMSNorm}(z_{s}^{\prime}) / 15)) & \in [0, 1]^{D_{y}}
\end{array}
$$

where $D_{z}$ is the size of a token (here 16), and $D_{y}$ is the # of labels (here 2).

Here $r$ runs over the context's steps $t_{0}, \ldots, t$ and the query's step $s$. $\mathrm{std}$ standardizes each input by its mean and standard deviation over the training samples. $e$ is the one-hot code of a label, with $\star$ as one more label. It stands for the query's unknown label, $y_{s} = \star$. So $W_{y}$ holds one learned vector for each label, and one for $\star$. $\mathrm{RMSNorm}$ divides a vector by the root of its mean square. The attention block turns the tokens into $z_{s}^{\prime}$.

Each box in the schematic holds the right-hand side of its equation, and the arrow out of it carries the left-hand side. The last box computes $f$ and takes its most probable label, $\hat y_{s}$.

```{image} architectures/transformer_block.svg
:alt: The attention block, in which the query's token attends to each token, then passes a feedforward layer
:class: schematic
```

*The attention block, which is the think ($g$) step. The query's token makes $q$. Each token, the query's included, makes a key $k_{r}$ and a value $v_{r}$. The block averages the values with weights $p_{r}$, then applies a feedforward layer, and adds each result to what went in.*

The attention block's schematic has one box for each right-hand side:

$$
\begin{array}{rcll}
\bar z_{r} & = & \mathrm{RMSNorm}(\lambda z_{r}) & \in \mathbb R^{D_{z}} \\
q & = & 1.2 \, \mathrm{RMSNorm}(R(W_{Q} \bar z_{s}, s)) & \in \mathbb R^{D_{z}} \\
k_{r} & = & 1.2 \, \mathrm{RMSNorm}(R(W_{K} \bar z_{r}, r)) & \in \mathbb R^{D_{z}} \\
v_{r} & = & W_{V} \bar z_{r} & \in \mathbb R^{D_{z}} \\
p_{r} & = & \exp(q^{\top} k_{r} / \sqrt{D_{z}}) \, / \, \sum_{r'} \exp(q^{\top} k_{r'} / \sqrt{D_{z}}) & \in (0, 1) \\
o & = & \lambda z_{s} + W_{O} \sum_{r} p_{r} v_{r} & \in \mathbb R^{D_{z}} \\
z_{s}^{\prime} & = & o + W_{2} \, \mathrm{ReLU}(W_{1} \, \mathrm{RMSNorm}(o))^{2} & \in \mathbb R^{D_{z}}, \text{ with 48 hidden units}
\end{array}
$$

Here $r$ and $r^{\prime}$ each run over every token's step. The parameters $\theta$ are the weights $W$ and two learned scalars whose sum is $\lambda$. $R$ is the rotary rotation of a vector by a step $r$. It turns each of the vector's 8 pairs of coordinates by the angle $\omega_{j} r$, with one frequency $\omega_{j} = \pi / j$ per pair, for $j = 1, 4, \ldots, 22$.

The weights $p_{r}$ are the usual scaled dot-product attention, with $q$ made from the query's token. $\mathrm{RMSNorm}$ gives $q$ and each $k_{r}$ a fixed length, so their product depends only on the angle between them. The two factors of 1.2 scale that product by 1.44, which lets the weights $p_{r}$ be more peaked. In the head, $15 \tanh(\cdot / 15)$ keeps each label's score between -15 and 15. Both constants are fixed, not learned, and come from [nanochat](https://github.com/karpathy/nanochat). The square after the ReLU is elementwise. Rotating $q$ by $s$ and $k_{r}$ by $r$ makes their product depend on the steps only through the offset $s - r$. The frequencies $\omega_{j}$ give periods of 2 to 44 steps. With one block, only the query's token needs an output, and nothing encodes the context's tokens before the query reads them.
