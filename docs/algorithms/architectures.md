# Architectures

One diagram per network the experiments run. Each draws the step a learner uses to predict. A plain circle is a source, a gray rounded box a featurizer with one input, a green circle a combiner with two or more inputs, a heavy box a collapsed named subgraph, and a blue wire a state carried to the next step. Gray wires carry values, and numbers on wires are widths. The weight counts assume one input and two classes, as on the switching and drift settings. `experiments/draw_architectures.py` draws every figure.

The tree learners, Forest, Oblique Forest and the online forests, have no network to draw, and [the Algorithms page](index.md) defines them. GPT-6.2 Astra is not drawn, since OpenAI does not publish its architecture.

(arch-mlp)=
## Pro-MLP and MLP

```{image} architectures/mlp.svg
:alt: Pro-MLP, a two-layer ReLU network on x and 50 harmonic features of the step
```

*__Figure 1.__ Pro-MLP is a two-layer ReLU network on $x$ and 50 harmonic features of the step. The step enters only through the fixed features $\sin \omega_{j} t$ and $\cos \omega_{j} t$, with $\omega_{j} = \pi / j$. MLP drops that branch and keeps 1,186 of the 2,786 weights. {class}`prolearn.nn.TorchMLPClassifier` builds it.*

(arch-tf)=
## TF

```{image} architectures/transformer.svg
:alt: TF, one block of rotary attention over tokens of x and label
```

*__Figure 2.__ TF follows [its pseudocode](tf.md). (a) The embedding $\alpha$ maps each sample's standardized $x$ and the one-hot code $\bar e(y)$ of its label to one 16-wide token. E is the label table inside $\alpha$, with a row for each label and one for the query's unknown label $\star$. TF has one block, $\beta$, and only the query's token passes through it. The context tokens enter $\beta$ only as keys and values. (b) Inside $\beta$: the query's token is scaled by two learned scalars, then goes through rotary attention with QK norm and a squared-ReLU feedforward, each wrapped by a residual sum. Rotation turns each query and key by its own step, so their dot product depends only on the offset $s - r$. This is the typical TF of [the context-learning page](../experiments/context-learning.md), with 2,658 weights. {class}`prolearn.nn.TorchTransformerClassifier` builds it.*

(arch-gru)=
## GRU

```{image} architectures/gru.svg
:alt: The GRU, unrolled over the context and then over empty inputs to the query step
```

*__Figure 3.__ The GRU reads the context oldest first, then ticks forward on empty inputs to the query's step, so any clock it keeps lives in its state. (a) Each input joins the standardized $x$ and the one-hot label, and the empty input is all zeros. Two stacked GRU layers of 16 carry their states across steps (blue). The head joins the top state at the query's step with the query's standardized $x$. (b) One GRU layer, as `torch.nn.GRU` computes it. It has 2,802 weights. {class}`prolearn.nn.TorchGRUClassifier` builds it, and [the GRU](gru.md) gives its pseudocode.*

(arch-deepar)=
## DeepAR

```{image} architectures/deepar.svg
:alt: DeepAR, an LSTM that reads the last label and the current x and outputs a Student-t
```

*__Figure 4.__ DeepAR is an LSTM that reads the last label and the current $x$, and outputs a Student-t over the next label. In the future it feeds back its own mean. prolearn clips the median, which equals the mean, to the interval from 0 to 1 and thresholds it at one half. Two sizes run: the `neuralforecast` default, with 200,072 weights, and a small one of 2,768, near Pro-MLP's size. {class}`prolearn.baselines.DeepARClassifier` wraps it.*

(arch-chronos2)=
## Chronos-2

```{image} architectures/chronos2.svg
:alt: Chronos-2, a pretrained encoder over patches of the label series with x as a covariate
```

*__Figure 5.__ Chronos-2 forecasts the label series with $x$ as a covariate known in the future, and prolearn trains nothing. (a) prolearn reads the median of 21 quantiles, clips it and thresholds it. (b) The published model patches each series, embeds the patches, and runs 12 blocks that attend along time within a series and across the series of a group (Ansari et al. 2025, [arXiv 2510.15821](https://arxiv.org/abs/2510.15821)). Its sizes come from its [config](https://huggingface.co/amazon/chronos-2/blob/main/config.json). {class}`prolearn.baselines.Chronos2Classifier` wraps it.*

(arch-qwen)=
## Qwen

```{image} architectures/qwen.svg
:alt: Qwen, which reads the history as text and writes a label per query row
```

*__Figure 6.__ Qwen reads the history as text and writes a label for each query row. (a) prolearn builds one prompt per chunk of at most 20 query rows, and reads one line `i,y` per row from the reply, as [the in-context pseudocode](in-context.md) gives. (b) Qwen3.5-0.8B stacks six groups of three Gated DeltaNet layers and one gated attention layer. The DeltaNet layers keep a fixed-size state. The attention layers keep a cache that grows with the context. Its sizes come from its [config](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json). {class}`prolearn.baselines.QwenClassifier` wraps it.*

(arch-gemma)=
## Gemma

```{image} architectures/gemma.svg
:alt: Gemma 4 E2B, sliding-window and full-attention layers with per-layer embeddings
```

*__Figure 7.__ Gemma runs the same text protocol as Qwen with another model. Gemma 4 E2B repeats four sliding-window layers and one full-attention layer seven times. Each layer also reads its own per-token embedding. Logits are capped at $z \mapsto 30 \tanh(z / 30)$. Its sizes come from its [config](https://huggingface.co/google/gemma-4-E2B-it/blob/main/config.json). {class}`prolearn.baselines.GemmaClassifier` wraps it.*

## Limits

- **DeepAR input alignment.** The figure feeds $y_{r-1}$ with $x_{r}$, as Salinas et al. (2020) define DeepAR. The alignment inside `neuralforecast`'s window code is not traced.
- **Chronos-2 blocks.** The paper says each block alternates time and group attention and follows the T5 encoder. The figure leaves out the residual sums and norms inside a block.
- **Gemma fields.** The config sets `use_double_wide_mlp` and `num_kv_shared_layers`, which the model card does not explain. The figure prints them without interpreting them.
- **Language model weights.** prolearn pins no revision for Qwen or Gemma, so a run serves whatever their `main` held. The figures follow the configs on `main` in December 2026. Chronos-2 is pinned.
