# Transformer

The Transformer is a network for {doc}`the context agent <context-learner>`. It thinks by attention. It turns each sample in the context into one token, made from the sample's input and label. The query is the future sample to label: its step $s$ and its input $x_{s}$, with no label yet. It gets a token in the same way, with a learned vector, $\star$, in place of the label. The query's token then attends to the context's tokens and to itself. Steps enter only through attention, which rotates each token's vectors by its step. So the Transformer sees the offsets between steps, and reads no time features.[^arms]

(arch-transformer)=
(rope-transformer)=
## Architecture

The network below runs three steps of {ref}`the context agent <the-context-learner>`, each bracketed in green. Perceive ($h$) maps each sample of the context $\mathcal D_{t-C+1:t}$, and the query, to a token $b_{r}$, with learned weights. The tokens are the beliefs. Think ($u$) is the attention block, which updates the query's token from all the tokens. There is one block, so it thinks once, $K_{s} = 1$. Decide ($f$) is the head, which turns the result, $b_{s}^{\prime}$, into a distribution over labels. Learn ($g$) sets the parameters $\theta$.

```{image} architectures/transformer.svg
:alt: The Transformer, which turns each sample and the query into a token and passes them to one attention block
:class: schematic
```

*The network. The first row of boxes turns each sample's input and label into its token, $b_{r}$, with the same weights for each. The query has $\star$ in place of a label. The left column stands for each of the context's 64 samples. The network has 2,658 weights. {class}`prolearn.nn.TorchTransformerClassifier` builds it, with `rope_base="harmonic"` and `rope_stride=3`.*

For a query with input $x_{s}$ at step $s > t$, where $t$ is the latest step seen, the network computes these equations, for one sample per step and one block with one attention head:

$$
\begin{array}{rcll}
b_{r} & = & \mathrm{RMSNorm}(W_{\mathrm{in}} \, \mathrm{std}(x_{r}) + E(y_{r})) & \in \mathbb R^{M} \\
& & \rlap{\text{where } M \text{ is the size of a token (here 16)}} & \\
a & = & 15 \tanh(W_{\mathrm{head}} \, \mathrm{RMSNorm}(b_{s}^{\prime}) / 15) & \in \mathbb R^{L} \\
& & \rlap{\text{where } L \text{ is the \# of labels (here 2)}} & \\
f(\cdot \mid b_{s}^{\prime}; \theta) & = & \mathrm{softmax}(a) & \in [0, 1]^{L}
\end{array}
$$

Here $r$ runs over the context's steps $t_{0}, \ldots, t$ and the query's step $s$. $\mathrm{std}$ standardizes each input by its mean and standard deviation over the training samples. $E$ looks up one learned vector for each label, and one for $\star$, which stands for the query's unknown label, $y_{s} = \star$. $\mathrm{RMSNorm}$ divides a vector by the root of its mean square. The attention block turns the tokens into $b_{s}^{\prime}$.

Each box in the schematic holds the right-hand side of its equation, and the arrow out of it carries the left-hand side. The last box computes $f$ and takes its most probable label, $\hat y_{s}$.

```{image} architectures/transformer_block.svg
:alt: The attention block, in which the query's token attends to each token, then passes a feedforward layer
:class: schematic
```

*The attention block, which is the think ($u$) step. The query's token makes $q$. Each token, the query's included, makes a key $k_{r}$ and a value $v_{r}$. The block averages the values with weights $p_{r}$, then applies a feedforward layer, and adds each result to what went in.*

The attention block's schematic has one box for each right-hand side:

$$
\begin{array}{rcll}
\bar b_{r} & = & \mathrm{RMSNorm}(\lambda b_{r}) & \in \mathbb R^{M} \\
q & = & 1.2 \, \mathrm{RMSNorm}(R(W_{Q} \bar b_{s}, s)) & \in \mathbb R^{M} \\
k_{r} & = & 1.2 \, \mathrm{RMSNorm}(R(W_{K} \bar b_{r}, r)) & \in \mathbb R^{M} \\
v_{r} & = & W_{V} \bar b_{r} & \in \mathbb R^{M} \\
p_{r} & = & \exp(q^{\top} k_{r} / \sqrt{M}) \, / \, \sum_{r'} \exp(q^{\top} k_{r'} / \sqrt{M}) & \in (0, 1) \\
o & = & \lambda b_{s} + W_{O} \sum_{r} p_{r} v_{r} & \in \mathbb R^{M} \\
b_{s}^{\prime} & = & o + W_{2} \, \mathrm{ReLU}(W_{1} \, \mathrm{RMSNorm}(o))^{2} & \in \mathbb R^{M}, \text{ with 48 hidden units}
\end{array}
$$

Here $r$ and $r^{\prime}$ each run over every token's step. The parameters $\theta$ are the weights $W$, the vectors of $E$, and two learned scalars whose sum is $\lambda$. $R$ is the rotary rotation of a vector by a step $r$. It turns each of the vector's 8 pairs of coordinates by the angle $\omega_{j} r$, with one frequency $\omega_{j} = \pi / j$ per pair, for $j = 1, 4, \ldots, 22$.

The weights $p_{r}$ are the usual scaled dot-product attention, with $q$ made from the query's token. The square after the ReLU is elementwise. Rotating $q$ by $s$ and $k_{r}$ by $r$ makes their product depend on the steps only through the offset $s - r$. The frequencies $\omega_{j}$ give periods of 2 to 44 steps. With one block, only the query's token needs an output, and nothing encodes the context's tokens before the query reads them.

[^arms]: The switching experiments run the Transformer at about Pro-MLP's size. Its rotary frequencies are $\pi / j$ for $j = 1, 4, \ldots, 22$, a harmonic ladder like that of Pro-MLP's features.
