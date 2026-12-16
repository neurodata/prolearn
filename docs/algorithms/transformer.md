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

Each box in the network's schematic holds one right-hand side, and the arrow out of it carries the left-hand side. The last column gives its space:

$$
\begin{array}{rcll}
b_{r} & = & \mathrm{RMSNorm}(W_{\mathrm{in}} \, \mathrm{std}(x_{r}) + E(y_{r})) & \in \mathbb R^{M} \\
a & = & 15 \tanh(W_{\mathrm{head}} \, \mathrm{RMSNorm}(b_{s}^{\prime}) / 15) & \in \mathbb R^{L} \\
f(\cdot \mid b_{s}^{\prime}; \theta) & = & \mathrm{softmax}(a) & \in [0, 1]^{L}
\end{array}
$$

Here $b_{r}$ is the token of step $r$, where $r$ runs over the context's steps $t_{0}, \ldots, t$ and the query's step $s$. The query's input is $x_{s}$, and $y_{s} = \star$. The attention block turns the tokens into $b_{s}^{\prime}$, and $a$ holds one score per label. The last box computes $f$ and takes its most probable label, $\hat y_{s}$.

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
b_{s}^{\prime} & = & o + W_{2} \, \mathrm{ReLU}(W_{1} \, \mathrm{RMSNorm}(o))^{2} & \in \mathbb R^{M}
\end{array}
$$

Here $r$ and $r^{\prime}$ each run over every token's step. The equations are for one block with one attention head, and one sample per step, with:

- $P \in \mathbb Z_{>0}$: the number of inputs per sample, so $x_{r}$ has $P$ entries. Here $P = 1$
- $L \in \mathbb Z_{>0}$: the number of labels. Here $L = 2$
- $M \in \mathbb Z_{>0}$: the size of a token. Here $M = 16$
- $F \in \mathbb Z_{>0}$: the number of hidden units in the feedforward layer. Here $F = 48$
- $s \in \mathbb Z_{>0}$ and $x_{s} \in \mathcal X \subseteq \mathbb R^{P}$: the query, which is the step and input of the future sample to label, with $s > t$, the latest step seen
- $\mathcal D_{t-C+1:t}$: a context, the latest $C \in \mathbb Z_{>0}$ samples through step $t$, each $\left(r, x_{r}, y_{r}\right)$ in $\mathbb Z_{>0} \times \mathcal X \times \mathcal Y$, the oldest at step $t_{0}$. The labels $\mathcal Y$ are a finite set of $L$ labels
- $\theta \in \Theta$: the parameters
    - $W_{\mathrm{in}} \in \mathbb R^{M \times P}$: the input weights
    - $E : \mathcal Y \cup \lbrace \star \rbrace \to \mathbb R^{M}$: a lookup table with one learned vector for each label and one for $\star$, which stands for the query's unknown label
    - $\lambda_{\mathrm{res}}$ and $\lambda_{\mathrm{in}}$ in $\mathbb R$: two learned scalars, with sum $\lambda$
    - $W_{Q}, W_{K}, W_{V}, W_{O} \in \mathbb R^{M \times M}$: the query, key, value and output weights
    - $W_{1} \in \mathbb R^{F \times M}$ and $W_{2} \in \mathbb R^{M \times F}$: the feedforward weights
    - $W_{\mathrm{head}} \in \mathbb R^{L \times M}$: the head's weights
- $\mathrm{std} : \mathbb R^{P} \to \mathbb R^{P}$: standardizes each input by its mean and standard deviation over the training samples
- $\mathrm{RMSNorm} : \mathbb R^{M} \to \mathbb R^{M}$: divides a vector by the root of its mean square
- $R : \mathbb R^{M} \times \mathbb Z_{>0} \to \mathbb R^{M}$: the rotary rotation of a vector by a step $r$. It turns each of the vector's 8 pairs of coordinates, at $M = 16$, by the angle $\omega_{j} r$, with one frequency $\omega_{j} = \pi / j$ per pair, for $j = 1, 4, \ldots, 22$

The weights $p_{r}$ are the usual scaled dot-product attention, with $q$ made from the query's token. The square after the ReLU is elementwise. Rotating $q$ by $s$ and $k_{r}$ by $r$ makes their product depend on the steps only through the offset $s - r$. The frequencies $\omega_{j}$ give periods of 2 to 44 steps. With one block, only the query's token needs an output, and nothing encodes the context's tokens before the query reads them.

[^arms]: The switching experiments run the Transformer at about Pro-MLP's size. Its rotary frequencies are $\pi / j$ for $j = 1, 4, \ldots, 22$, a harmonic ladder like that of Pro-MLP's features.
