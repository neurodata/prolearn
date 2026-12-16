# Transformer

The Transformer is a network for {doc}`the context agent <context-learner>`. It fills in three steps of {ref}`that agent's pseudocode <the-context-learner>`:

- **perceive ($h$)** turns each context sample's input and label into a token $z_{r}$. The query, the future sample to label, has a step $s$ and an input $x_{s}$ but no label yet. It becomes a token in the same way, with $\star$ in place of the label. No token depends on another, so all are made at once
- **think ($g$)** runs the attention block once, so $K_{s} = 1$. It compares the query's token with each of the context's tokens and with itself, through the product $q^{\top} k_{r}$ of two vectors made from the tokens. Each product gives a weight $\alpha_{r}$, and the block averages the tokens' values with those weights. {ref}`Its pseudocode <attention-block>` is below
- **decide ($f$)** is the head, which turns the result, $z_{s}^{\prime\prime}$, into a distribution over labels

Predicting the whole horizon, $T_{\mathrm{h}}$ steps, takes $N_{\mathrm{c}} + T_{\mathrm{h}}$ tokens, where $N_{\mathrm{c}}$ is the context length (here 64). Early in a stream the context is shorter. The queries never read each other, so each prediction stays independent of the others. Unlike {doc}`the GRU <gru>`, the Transformer thinks no longer for a query further ahead. Steps enter only through attention, which rotates each token's vectors by its step. So the Transformer sees the offsets between steps, and reads no time features.

(arch-transformer)=
(rope-transformer)=
## Architecture

```{image} architectures/transformer.svg
:alt: The Transformer, which turns each sample and the query into a token and passes them to one attention block
:class: schematic
```

*The network, for one sample per step. Green brackets mark the pseudocode's steps, and blue counts the tokens. The one query drawn, at step $s$, stands for all $T_{\mathrm{h}}$. Each box in the bottom row turns one sample's input and label into its token, $z_{r}$. The query has $\star$ in place of a label. The network has 2,658 weights. {class}`prolearn.nn.TorchTransformerClassifier` builds it, with `rope_base="harmonic"` and `rope_stride=3`.*

For a query with input $x_{s}$ at step $s > t$, where $t$ is the latest step seen, the network computes these equations, for one sample per step and one block with one attention head:

$$
\begin{array}{rcll}
z_{r} & = & \mathrm{RMSNorm}(W_{\mathrm{in}} \, \mathrm{std}(x_{r}) + W_{y} \, e(y_{r})) & \in \mathbb R^{D_{z}} \\
f(\cdot \mid z_{s}^{\prime\prime}; \theta) & = & \mathrm{softmax}(15 \tanh(W_{\mathrm{head}} \, \mathrm{RMSNorm}(z_{s}^{\prime\prime}) / 15)) & \in [0, 1]^{D_{y}}
\end{array}
$$

where $D_{z}$ is the size of a token (here 16), and $D_{y}$ is the # of labels (here 2).

Here $r$ runs over the context's steps $t_{0}, \ldots, t$ and the query's step $s$. $\mathrm{std}$ standardizes each input by its mean and standard deviation over the training samples. $e$ is the one-hot code of a label, with $\star$ as one more label. It stands for the query's unknown label, $y_{s} = \star$. So $W_{y}$ holds one learned vector for each label, and one for $\star$. $\mathrm{RMSNorm}$ divides a vector by the root of its mean square. The attention block turns the tokens into $z_{s}^{\prime\prime}$.

Each box in the schematic holds the right-hand side of its equation, and the arrow out of it carries the left-hand side. The last box computes $f$ and takes its most probable label, $\hat y_{s}$.

(attention-block)=
## Subroutine: think

The think ($g$) step of {ref}`the context agent <the-context-learner>` calls it. It is one attention block.

```{image} architectures/transformer_block.svg
:alt: The attention block, in which the query's token attends to each token, then passes a feedforward layer
:class: schematic
```

*The attention block, for one query. Its boxes hold the right-hand sides below, with compare and normalize in one box. The query's token makes $q$. Each token, the query's included, makes a key $k_{r}$ and a value $v_{r}$. The block averages the values with weights $\alpha_{r}$, then applies a feedforward layer, and adds each result to what went in.*

**Input:**

- $z_{r} \in \mathbb R^{D_{z}}$ for $r = t_{0}, \ldots, t$: the context's tokens
- $z_{s} \in \mathbb R^{D_{z}}$ for $s = t + 1, \ldots, t + T_{\mathrm{h}}$: the queries' tokens

**Output:**

- $z_{s}^{\prime\prime} \in \mathbb R^{D_{z}}$ for each $s$: the queries' updated tokens

> 1. **for** $r = t_{0}, \ldots, t$ **do** `# the context, once for all queries`
>     - $\bar z_{r} \gets \mathrm{RMSNorm}(\lambda z_{r})$
>     - $k_{r} \gets 1.2 \, \mathrm{RMSNorm}(R(W_{K} \bar z_{r}, r))$
>     - $v_{r} \gets W_{V} \bar z_{r}$
>
>     **end for**
> 2. **for** $s = t + 1, \ldots, t + T_{\mathrm{h}}$ **do** `# each query on its own, all at once`
>     - $\bar z_{s} \gets \mathrm{RMSNorm}(\lambda z_{s})$
>     - $q \gets 1.2 \, \mathrm{RMSNorm}(R(W_{Q} \bar z_{s}, s))$
>     - $k_{s} \gets 1.2 \, \mathrm{RMSNorm}(R(W_{K} \bar z_{s}, s))$ `# the query is also compared with itself`
>     - $v_{s} \gets W_{V} \bar z_{s}$
>     - **for** $r = t_{0}, \ldots, t$ and $r = s$ **do** `# N_c + 1 comparisons`
>         - **compare:** $\tilde \alpha_{r} \gets \exp(q^{\top} k_{r} / \sqrt{D_{z}})$
>
>         **end for**
>     - **normalize:** $\alpha_{r} \gets \tilde \alpha_{r} \, / \, \sum_{r'} \tilde \alpha_{r'}$ for each $r$
>     - **average:** $z_{s}^{\prime} \gets \lambda z_{s} + W_{O} \sum_{r} \alpha_{r} v_{r}$
>     - **feedforward:** $z_{s}^{\prime\prime} \gets z_{s}^{\prime} + W_{2} \, \mathrm{ReLU}(W_{1} \, \mathrm{RMSNorm}(z_{s}^{\prime}))^{2}$ `# 48 hidden units`
>
>     **end for**

**Cost.** The two nested loops in step 2 make $T_{\mathrm{h}} (N_{\mathrm{c}} + 1)$ comparisons, the product of two lengths. That is linear in each, since one loop runs over queries and the other over the context. It becomes quadratic when both loops run over the same tokens. With more than one block, they do: each block but the last also updates the context's tokens, and compares each of them with the whole context, for $N_{\mathrm{c}}^{2}$ more comparisons. This network has one block, so its predictions have no such term. In training, the code computes the product for every pair of tokens and masks the pairs it does not use, so that cost is quadratic.

Here $r^{\prime}$ runs over the same steps as $r$: the context's and the query's own, never another query's. The parameters $\theta$ are the weights $W$ and two learned scalars whose sum is $\lambda$. $R$ is the rotary rotation of a vector by a step $r$. It turns each of the vector's 8 pairs of coordinates by the angle $\omega_{j} r$, with one frequency $\omega_{j} = \pi / j$ per pair, for $j = 1, 4, \ldots, 22$.

The weights $\alpha_{r}$ are the usual scaled dot-product attention, with $q$ made from the query's token. $\mathrm{RMSNorm}$ gives $q$ and each $k_{r}$ a fixed length, so their product depends only on the angle between them. The two factors of 1.2 scale that product by 1.44, which lets the weights $\alpha_{r}$ be more peaked. In the head, $15 \tanh(\cdot / 15)$ keeps each label's score between -15 and 15. Both constants are fixed, not learned, and come from [nanochat](https://github.com/karpathy/nanochat). The square after the ReLU is elementwise. Rotating $q$ by $s$ and $k_{r}$ by $r$ makes their product depend on the steps only through the offset $s - r$. The frequencies $\omega_{j}$ give periods of 2 to 44 steps. With one block, only the query's token needs an output, and nothing encodes the context's tokens before the query reads them.
