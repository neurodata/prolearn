# Transformer

The Transformer fills the predictive distribution $f$ of {doc}`the context learner <context-learner>`. A context of $C$ samples is $C$ tokens, one per sample, each made from that sample's input and label. The query is one more token, made from its input and a learned stand-in for its unknown label. The query's token attends to the context's tokens and to itself. Attention rotates each query and key by its token's step, so the Transformer sees the offsets between steps and reads no time features.[^arms]

(rope-transformer)=
## Algorithm: the Transformer's predictive distribution

The algorithm fills only $f$: perceive ($h$), infer ($u$) and learn ($g$) run as in {doc}`the context learner <context-learner>`, with the same losses. It has one block with one attention head, and assumes one sample per step.

**Input:**

- $s \in \mathbb Z_{>0}$ and $x \in \mathcal X \subseteq \mathbb R^{P}$: a query's step and input, with $s > t$, the latest step seen
- $\mathcal K_{t}$: a context, the latest $C \in \mathbb Z_{>0}$ samples through step $t$, each $\left(r, x_{r}, y_{r}\right)$ in $\mathbb Z_{>0} \times \mathcal X \times \mathcal Y$, the oldest at step $t_{0}$. The labels $\mathcal Y$ are a finite set of size $L$
- $\theta \in \Theta$: the parameters, for a token width $M \in \mathbb Z_{>0}$ and a feedforward width $F \in \mathbb Z_{>0}$
    - $W_{\mathrm{in}} \in \mathbb R^{M \times P}$: the input weights
    - $E : \mathcal Y \cup \lbrace \star \rbrace \to \mathbb R^{M}$: the label embedding, a lookup table with one learned vector for each label and one for $\star$, which stands for the query's unknown label
    - $\lambda_{\mathrm{res}}$ and $\lambda_{\mathrm{in}}$ in $\mathbb R$: two learned scalars, with sum $\lambda$
    - $W_{Q}, W_{K}, W_{V}, W_{O} \in \mathbb R^{M \times M}$: the query, key, value and output weights
    - $W_{\mathrm{fc}} \in \mathbb R^{F \times M}$ and $W_{2} \in \mathbb R^{M \times F}$: the feedforward weights
    - $W_{\mathrm{head}} \in \mathbb R^{L \times M}$: the head's weights
- $\mathrm{std} : \mathbb R^{P} \to \mathbb R^{P}$: standardizes each input by its mean and standard deviation over the training samples
- $\mathrm{RMSNorm} : \mathbb R^{M} \to \mathbb R^{M}$: divides a vector by the root of its mean square
- $R : \mathbb R^{M} \times \mathbb Z_{>0} \to \mathbb R^{M}$: the rotary rotation of a vector by a step $r$. It turns each of the vector's 8 pairs of coordinates, at $M = 16$, by the angle $\omega_{j} r$, with one frequency $\omega_{j} = \pi / j$ per pair, for $j = 1, 4, \ldots, 22$

**Output:** the distribution $f(\cdot \mid s, x, \mathcal K_{t}; \theta)$ in $\mathcal P(\mathcal Y)$

1. **embed:** make one token in $\mathbb R^{M}$ per context sample, and one for the query
    - $a_{r}$ is the RMSNorm of $W_{\mathrm{in}} \mathrm{std}(x_{r}) + E(y_{r})$, for $r = t_{0}, \ldots, t$
    - $a_{s}$ is the RMSNorm of $W_{\mathrm{in}} \mathrm{std}(x) + E(\star)$
2. **queries, keys and values:** all in $\mathbb R^{M}$, with $\bar a_{r} = \mathrm{RMSNorm}(\lambda a_{r})$, for $r = t_{0}, \ldots, t$ and $r = s$
    - $q = 1.2 \mathrm{RMSNorm}(R(W_{Q} \bar a_{s}, s))$
    - $k_{r} = 1.2 \mathrm{RMSNorm}(R(W_{K} \bar a_{r}, r))$
    - $v_{r} = W_{V} \bar a_{r}$
3. **attend:** the weights $p_{r} \in (0, 1)$ are the softmax over $r$ of $q^{\top} k_{r} / \sqrt{M}$, and $b = \lambda a_{s} + W_{O} \sum_{r} p_{r} v_{r}$
4. **feed forward:** $z = b + W_{2} \mathrm{ReLU}(W_{\mathrm{fc}} \bar b)^{2}$, squared elementwise, with $\bar b = \mathrm{RMSNorm}(b)$
5. **read out:** the logits are $c = 15 \tanh(W_{\mathrm{head}} \bar z / 15)$ with $\bar z = \mathrm{RMSNorm}(z)$, and $f(\cdot \mid s, x, \mathcal K_{t}; \theta)$ is the softmax of $c$

Step 3 is the usual scaled dot-product attention, for one query. Rotating $q$ by $s$ and $k_{r}$ by $r$ makes their product depend on the steps only through the offset $s - r$. The frequencies $\omega_{j}$ give periods of 2 to 44 steps. With one block, only the query's token needs an output, and nothing encodes the context's tokens before the query reads them.

**Code.** {class}`prolearn.nn.TorchTransformerClassifier` with `rope_base="harmonic"` and `rope_stride=3`.

(arch-transformer)=
## Architecture

```{image} architectures/transformer.svg
:alt: The Transformer, one block of rotary attention over tokens of x and label
:class: schematic
```

*__Figure 1.__ The Transformer, in the pseudocode's symbols. (a) Each context sample becomes one token, from its input and its label, so a context of 64 samples is 64 tokens. The figure draws the oldest and the latest. The query becomes one more token, with $\star$ for its label. The boxes marked "embed" share their weights. There is one attention block, and only the query's token passes through it. The context's tokens enter it as keys and values. (b) Inside the block: the query's token makes $q$, $k_{s}$ and $v_{s}$, attends to itself and to the context's keys $k_{r}$ and values $v_{r}$, then passes a squared-ReLU feedforward layer, each wrapped by a residual sum. Here $M = 16$, $F = 48$, $P = 1$ and $L = 2$. This is the typical Transformer of [the context-learning page](../experiments/context-learning.md), with 2,658 weights. {class}`prolearn.nn.TorchTransformerClassifier` builds it.*

[^arms]: The switching experiments run the Transformer at about Pro-MLP's size. Its rotary frequencies are $\pi / j$ for $j = 1, 4, \ldots, 22$, a harmonic ladder like that of Pro-MLP's features. Transformer (large), on [the size page](../experiments/size-and-cost.md), has the default sizes and frequencies.
