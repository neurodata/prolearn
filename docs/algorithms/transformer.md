# Transformer

The Transformer fills the predictive distribution $f$ of {doc}`the context learner <context-learner>`. Each context sample is one token, and the query is one more token whose label is replaced by a learned code. Attention rotates each query and key by the token's offset from the query, so the Transformer sees offsets and reads no time features.[^arms]

The symbols below are the Transformer's own. The rest are in the context learners section of {doc}`the notation <notation>`.

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $\star$ | the query's unknown label, a symbol outside $\mathcal Y$ |
| $\bar e : \mathcal Y \cup \lbrace \star \rbrace \to \lbrace 0, 1\rbrace^{L+1}$ | the one-hot code of a label or of $\star$, so the query's label row is learned on its own |
| $\alpha$ | the embedding, from $\mathcal X \times \lbrace 0, 1\rbrace^{L+1} \times \Theta^{a}$ to $\mathbb R^{M}$ |
| $a_{r} \in \mathbb R^{M}$ | the token of the context sample at step $r$, or of the query when $r = s$ |
| $\mathcal A_{s}$ | the tokens $a_{r}$ for $r = t_{0}, \ldots, t$ and $r = s$, each with its offset $s - r$ from the query |
| $\beta$ | one Transformer block with rotary attention, from $\mathbb R^{M} \times (\mathbb R^{M} \times \mathbb Z_{\ge 0})^{\ast} \times \Theta^{b}$ to $\mathbb R^{M}$ |
| $\omega_{k} \in (0, \pi]$ | the rotary frequency of pair $k$ of each query and key |
| $q \in \mathbb R^{M}$ | the query's summary that the head reads |
| $\Theta^{a}$, $\Theta^{b}$ | the embedding's and the block's parameter spaces, with $\Theta = \Theta^{a} \times \Theta^{b} \times \Theta^{h}$ |
```

(rope-transformer)=
## Algorithm: the Transformer's predictive distribution

The Transformer reaches each query by attention that sees only offsets. It fills only $f$: perceive ($h$), infer ($u$) and learn ($g$) run as in {doc}`the context learner <context-learner>`, with the same losses. It assumes one sample per step.

**Input:**

- $s$ and $x$: a query's step and input, with $s > t$
- $\mathcal K_{t}$: a context, the latest $C$ samples through step $t$, the oldest at step $t_{0}$
- $\theta = (\theta^{a}, \theta^{b}, \theta^{h})$: the embedding's, the block's and the head's parameters

**Output:** the distribution $f(\cdot \mid s, x, \mathcal K_{t}; \theta)$ in $\mathcal P(\mathcal Y)$

1. **embed:** $a_{r} = \alpha(x_{r}, \bar e(y_{r}); \theta^{a})$ for $r = t_{0}, \ldots, t$, and $a_{s} = \alpha(x, \bar e(\star); \theta^{a})$
2. **attend:** $q = \beta(a_{s}, \mathcal A_{s}; \theta^{b})$
3. **read out:** $f(\cdot \mid s, x, \mathcal K_{t}; \theta)$ is the softmax of $\eta(q; \theta^{h})$, where the head $\eta$ reads the summary alone

The block $\beta$ is one Transformer block: attention from the query's token to the context tokens and to itself, then a feedforward layer, with residuals. Attention rotates pair $k$ of each query and key by the angle $\omega_{k} \Delta$, for a token at offset $\Delta$ from the query, so it sees only offsets. The angles follow the harmonic ladder $\omega_{k} = \pi / (1 + 3k)$, for $k = 0, \ldots, 7$, with periods of 2 to 44 steps. With one block, the query reads the context tokens themselves, and nothing encodes the context first.

**Code.** {class}`prolearn.nn.TorchTransformerClassifier` with `rope_base="harmonic"` and `rope_stride=3`.

(arch-transformer)=
## Architecture

```{image} architectures/transformer.svg
:alt: The Transformer, one block of rotary attention over tokens of x and label
:class: schematic
```

*__Figure 1.__ The Transformer, in the symbols above. (a) The embedding $\alpha$ maps each sample's standardized $x$ and the one-hot code $\bar e(y)$ of its label to one 16-wide token. E is the label table inside $\alpha$, with a row for each label and one for the query's unknown label $\star$. The Transformer has one block, $\beta$, and only the query's token passes through it. The context tokens enter $\beta$ only as keys and values. (b) Inside $\beta$: the query's token is scaled by two learned scalars, then goes through rotary attention with QK norm and a squared-ReLU feedforward, each wrapped by a residual sum. Rotation turns each query and key by its own step, so their dot product depends only on the offset $s - r$. This is the typical Transformer of [the context-learning page](../experiments/context-learning.md), with 2,658 weights. {class}`prolearn.nn.TorchTransformerClassifier` builds it.*

[^arms]: The switching experiments run the Transformer at about Pro-MLP's size. Its rotary frequencies are $\pi / j$ for $j = 1, 4, \ldots, 22$, a harmonic ladder like that of Pro-MLP's features. Two other Transformers appear in figures. Transformer (large, no query place) has the default sizes, and its attention sees only each token's place in the context, so the query takes the next place, whatever its step. Pro-Transformer adds the time features of each token's step to that token, with attention on places.
