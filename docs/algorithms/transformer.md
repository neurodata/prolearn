# Transformer

The Transformer fills the predictive distribution $f$ of {doc}`the context learner <context-learner>`. A context of $C$ samples is $C$ tokens, one per sample, each made from that sample's input and label. The query is one more token, made from its input and a learned stand-in for its unknown label. The query's token attends to the context's tokens and to itself. Attention rotates each query and key by its token's step, so the Transformer sees the offsets between steps and reads no time features.[^arms]

The symbols below are the Transformer's own. The rest are in the context learners section of {doc}`the notation <notation>`.

```{container} notation
| Symbol | Meaning |
| --- | --- |
| **Tokens** | |
| $\star \notin \mathcal Y$ | the query's unknown label, one symbol beside the labels |
| $\bar e : \mathcal Y \cup \lbrace \star \rbrace \to \lbrace 0, 1\rbrace^{L+1}$ | the one-hot code of a label or of $\star$ |
| $W_{\mathrm{in}} \in \mathbb R^{M \times P}$ | weights on the input |
| $E \in \mathbb R^{M \times (L+1)}$ | the label table, one column for each label and one for $\star$, so $E$ times $\bar e(y)$ is the column of $y$ |
| $a_{r} \in \mathbb R^{M}$ | the token of the context sample at step $r$, or of the query when $r = s$ |
| $\bar a_{r} \in \mathbb R^{M}$ | the token rescaled, as attention reads it |
| **Attention** | |
| $W_{Q}, W_{K}, W_{V}, W_{O} \in \mathbb R^{M \times M}$ | the query, key, value and output weights |
| $q \in \mathbb R^{M}$ | the attention query of the query's token |
| $k_{r} \in \mathbb R^{M}$, $v_{r} \in \mathbb R^{M}$ | the key and value of the token at step $r$ |
| $p_{r} \in (0, 1)$ | the attention weight on the token at step $r$. The weights sum to 1 |
| $R : \mathbb R^{M} \times \mathbb Z_{>0} \to \mathbb R^{M}$ | the rotary rotation of a vector by a step. It turns the $M / 2$ pairs of coordinates, each by its frequency times the step |
| $\omega_{j} \in (0, \pi]$, $j \in \lbrace 1, 4, \ldots, 22\rbrace$ | the rotary frequency of one pair, $\omega_{j} = \pi / j$ |
| **The rest of the block and the head** | |
| $\lambda_{\mathrm{res}}, \lambda_{\mathrm{in}}, \lambda \in \mathbb R$ | two learned scalars, and their sum $\lambda$ |
| $b \in \mathbb R^{M}$, $z \in \mathbb R^{M}$ | the query's vector after attention, and after the feedforward layer |
| $\bar b \in \mathbb R^{M}$, $\bar z \in \mathbb R^{M}$ | the same two vectors, rescaled |
| $F \in \mathbb Z_{>0}$ | the feedforward layer's width |
| $W_{\mathrm{fc}} \in \mathbb R^{F \times M}$, $W_{2} \in \mathbb R^{M \times F}$ | the feedforward layer's weights |
| $W_{\mathrm{head}} \in \mathbb R^{L \times M}$ | the head's weights |
| $c \in \mathbb R^{L}$ | the query's logits |
| **Functions with no parameters** | |
| $\mathrm{std} : \mathbb R^{P} \to \mathbb R^{P}$ | standardizes each input by its mean and standard deviation over the training samples |
| $\mathrm{RMSNorm} : \mathbb R^{M} \to \mathbb R^{M}$ | divides a vector by the root of its mean square |
| $\mathrm{ReLU}, \tanh, \mathrm{softmax} : \mathbb R^{n} \to \mathbb R^{n}$ | the usual functions, for any length $n \in \mathbb Z_{>0}$ |
```

(rope-transformer)=
## Algorithm: the Transformer's predictive distribution

The algorithm fills only $f$: perceive ($h$), infer ($u$) and learn ($g$) run as in {doc}`the context learner <context-learner>`, with the same losses. It has one block with one attention head, and assumes one sample per step.

**Input:**

- $s \in \mathbb Z_{>0}$ and $x \in \mathcal X$: a query's step and input, with $s > t$
- $\mathcal K_{t} \in \mathcal T^{\ast}$: a context, the latest $C$ samples through step $t$, the oldest at step $t_{0}$
- $\theta \in \Theta$: the parameters, namely $W_{\mathrm{in}}$, $E$, $\lambda_{\mathrm{res}}$, $\lambda_{\mathrm{in}}$, $W_{Q}$, $W_{K}$, $W_{V}$, $W_{O}$, $W_{\mathrm{fc}}$, $W_{2}$ and $W_{\mathrm{head}}$

**Output:** the distribution $f(\cdot \mid s, x, \mathcal K_{t}; \theta)$ in $\mathcal P(\mathcal Y)$

1. **embed:** make one token per context sample, and one for the query
    - $a_{r}$ is the RMSNorm of $W_{\mathrm{in}} \mathrm{std}(x_{r}) + E \bar e(y_{r})$, for $r = t_{0}, \ldots, t$
    - $a_{s}$ is the RMSNorm of $W_{\mathrm{in}} \mathrm{std}(x) + E \bar e(\star)$
2. **queries, keys and values:** with $\bar a_{r} = \mathrm{RMSNorm}(\lambda a_{r})$, for $r = t_{0}, \ldots, t$ and $r = s$
    - $q = 1.2 \mathrm{RMSNorm}(R(W_{Q} \bar a_{s}, s))$
    - $k_{r} = 1.2 \mathrm{RMSNorm}(R(W_{K} \bar a_{r}, r))$
    - $v_{r} = W_{V} \bar a_{r}$
3. **attend:** $p_{r}$ is the softmax over $r$ of $q^{\top} k_{r} / \sqrt{M}$, and $b = \lambda a_{s} + W_{O} \sum_{r} p_{r} v_{r}$
4. **feed forward:** $z = b + W_{2} \mathrm{ReLU}(W_{\mathrm{fc}} \bar b)^{2}$, squared elementwise, with $\bar b = \mathrm{RMSNorm}(b)$
5. **read out:** $c = 15 \tanh(W_{\mathrm{head}} \bar z / 15)$ with $\bar z = \mathrm{RMSNorm}(z)$, and $f(\cdot \mid s, x, \mathcal K_{t}; \theta)$ is the softmax of $c$

Step 3 is the usual scaled dot-product attention, for one query. Rotating $q$ by $s$ and $k_{r}$ by $r$ makes their product depend on the steps only through the offset $s - r$. The frequencies $\omega_{j} = \pi / j$ give periods of 2 to 44 steps. With one block, only the query's token needs an output, and nothing encodes the context's tokens before the query reads them.

**Code.** {class}`prolearn.nn.TorchTransformerClassifier` with `rope_base="harmonic"` and `rope_stride=3`.

(arch-transformer)=
## Architecture

```{image} architectures/transformer.svg
:alt: The Transformer, one block of rotary attention over tokens of x and label
:class: schematic
```

*__Figure 1.__ The Transformer, in the symbols above. (a) Each context sample becomes one token, from its input and its label, so a context of 64 samples is 64 tokens. The figure draws the oldest and the latest. The query becomes one more token, with $\star$ for its label. The boxes marked "embed" share their weights. There is one attention block, and only the query's token passes through it. The context's tokens enter it as keys and values. (b) Inside the block: the query's token makes $q$, $k_{s}$ and $v_{s}$, attends to itself and to the context's keys $k_{r}$ and values $v_{r}$, then passes a squared-ReLU feedforward layer, each wrapped by a residual sum. Here $M = 16$, $F = 48$, $P = 1$ and $L = 2$. This is the typical Transformer of [the context-learning page](../experiments/context-learning.md), with 2,658 weights. {class}`prolearn.nn.TorchTransformerClassifier` builds it.*

[^arms]: The switching experiments run the Transformer at about Pro-MLP's size. Its rotary frequencies are $\pi / j$ for $j = 1, 4, \ldots, 22$, a harmonic ladder like that of Pro-MLP's features. Two other Transformers appear in figures. Transformer (large, no query place) has the default sizes, and its attention sees only each token's place in the context, so the query takes the next place, whatever its step. Pro-Transformer adds the time features of each token's step to that token, with attention on places.
