# Language Models in Context

Gives a language model the history as text, and asks it for the labels of one future's rows. The model's parameters never change, and it trains on nothing. Each future is its own call, or each chunk of its rows, so the rows of one future never see another's. Astra, {class}`prolearn.baselines.AstraClassifier`, runs it with OpenAI's GPT-6.2 Astra. Qwen, {class}`prolearn.baselines.QwenClassifier`, and Gemma, {class}`prolearn.baselines.GemmaClassifier`, run it with Qwen3.5-0.8B and Gemma 4 E2B, open-weight models, on a GPU.

## Architectures

The prompt is what a language model perceives. It thinks in its layers, once per layer for each token it reads or writes. Its internal representation, $z$, is the tokens' vectors, and the keys, values and states its layers keep. The experiments turn off the setting that Qwen and Gemma call thinking, so neither writes reasoning text before it answers. That text would be more loops of the think step, with no new data.

prolearn pins no revision for Qwen or Gemma, so a run serves whatever their `main` held. The figures follow the configs on `main` in December 2026. GPT-6.2 Astra is not drawn, since OpenAI does not publish its architecture.

```{image} architectures/lm_prompt.svg
:alt: A prompt of history rows and query rows goes to Qwen or Gemma, which replies with one label per row
:class: schematic
```

*Each prompt holds the task, every history row, and at most 20 query rows of one future. The model replies with one line `i,y` per query row, as in the pseudocode below. The rows shown are a sketch of the format.*

(arch-qwen)=
### Qwen

```{image} architectures/qwen.svg
:alt: Qwen3.5-0.8B, six groups of three linear-attention layers and one gated attention layer
:class: schematic
```

*Qwen3.5-0.8B repeats three linear-attention layers and one gated attention layer six times. The linear-attention layers, which the model card calls Gated DeltaNet, keep a state of fixed size (blue). The attention layers keep keys and values that grow with the context. Its vectors have width 1,024, for 248,320 tokens, and the output weights are the same table. Sizes come from its [config](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json). The experiments turn its thinking off, and sample with temperature 0.7, top-p 0.8, top-k 20 and presence penalty 1.5. {class}`prolearn.baselines.QwenClassifier` wraps it.*

(arch-gemma)=
### Gemma

```{image} architectures/gemma.svg
:alt: Gemma 4 E2B, seven groups of four sliding-window layers and one full-attention layer, each with its own vector per token
:class: schematic
```

*Gemma 4 E2B repeats four sliding-window layers and one full-attention layer seven times. The sliding-window layers keep keys and values for the last 512 tokens (blue). Each layer also reads its own vector for each token, of width 256. The token vectors have width 1,536, for 262,144 tokens, and the output weights are the same table. A scaled tanh caps the scores at 30 in size. Sizes come from its [config](https://huggingface.co/google/gemma-4-E2B-it/blob/main/config.json). The config also sets `use_double_wide_mlp` and `num_kv_shared_layers`, which the model card does not explain, so the figure leaves them out. The experiments turn its thinking off, and sample with temperature 1.0, top-p 0.95 and top-k 64. {class}`prolearn.baselines.GemmaClassifier` wraps it.*

## Labeling futures in context

**Input:**

- $\mathcal D_{1:t}$, a sequence in $\mathbb Z_{>0} \times \mathcal X \times \mathcal Y$: the history, $\left(s, x_{s}, y_{s}\right)$ for $s = 1, \ldots, t$, with inputs in $\mathcal X \subseteq \mathbb R^{D_{x}}$ and labels in a finite set $\mathcal Y$
- $\left(t+\Delta, x_{t+\Delta}^{(k)}\right)$ in $\mathbb Z_{>0} \times \mathcal X$, for $k = 1, \ldots, K$ and $\Delta = 1, \ldots, T_{\mathrm{h}}$: the query rows of $K$ futures, each $T_{\mathrm{h}}$ steps long

**Output:**

- $\hat y_{t+\Delta}^{(k)} \in \mathcal Y$ for each $k$ and $\Delta$: predicted labels

<!-- step: in_context.perceive -->
<!-- step: in_context.chunk -->
<!-- step: in_context.prompt -->
<!-- step: in_context.ask -->
<!-- step: in_context.decide -->

1. **perceive:** keep $\mathcal D_{1:t}$ `# SL: would then learn. Here nothing is trained`
2. **for** $k = 1, \ldots, K$ **do**
    1. **chunk:** split the $T_{\mathrm{h}}$ query rows of future $k$, in step order, into consecutive chunks of at most $Q$ rows
    2. **for** each chunk **do**
        1. **prompt:** write as text the task, the rows of $\mathcal D_{1:t}$, and the chunk's query rows, numbered from 1
        2. **for** $r = 0, 1, \ldots, R$ **do**
            1. **ask:** send the prompt to the model, which thinks, and read each query row's label from its reply, by the row's number
            2. stop if the reply labels at least one query row and no command ran
        3. **end for**
    3. **end for**
    4. **decide:** $\hat y_{t+\Delta}^{(k)}$ is the label read for row $t+\Delta$. A row the last reply to its chunk leaves unlabeled counts as an error
3. **end for**

where:

- $Q \in \lbrace 1, \ldots, T_{\mathrm{h}}\rbrace$ is the most query rows per call, $T_{\mathrm{h}}$ unless set
- $R \in \mathbb Z_{\ge 0}$ is the # of retries
- the model is a language model, for example GPT-6.2 Astra, Qwen3.5-0.8B or Gemma 4 E2B

**Other cases.** At $t = 0$ the history is empty, and the prompt holds only the query rows. Instantaneous risk asks once, with the history $\mathcal D_{1:t-1}$ and the rows of step $t$ as the queries. When a step holds several samples, the history holds a row for each, and a future's query rows are all of its samples over the $T_{\mathrm{h}}$ steps.

**Text.** The history's rows are `t,x,y`, one sample per line in step order, and the query rows are `i,t,x`, with `i` in $\lbrace 1, \ldots, Q\rbrace$ the row's number in its chunk. Numbers are written to 4 significant figures, and steps as integers. The prompt gives no hint that the rule changes over time. It asks for one line `i,y` per query row, and asks the model to answer without running commands. Each label is matched to its row by `i`, so a model that loses count leaves only the rows it skips unlabeled. A row labeled twice with different labels stays unlabeled. A reply is bad if it has no usable `i,y` line, or if the model ran a command or used another tool.

**Qwen.** The worker in `baselines/qwen/` starts a vLLM server on the job's GPU and posts each call to its chat endpoint, at most 4 at a time. The model is `Qwen/Qwen3.5-0.8B` in bf16, under Apache-2.0. Thinking is off, with the model card's sampling for that mode. Each call asks for at most $Q = 20$ query rows. Asked for all $T_{\mathrm{h}} = 200$ rows of a future at once, a pilot left most rows unlabeled. With thinking on and capped at 2048 tokens, a pilot run wrote no labels: past the cap the model kept reasoning. The retry rule, the prompt and the failure rule are Astra's. Each checkpoint records the tokens, calls, bad replies, unlabeled rows and GPU-seconds. Its FLOPs are an estimate, 2 FLOPs per parameter per token.

**Gemma.** The worker in `baselines/gemma/` is Qwen's with the model swapped: `google/gemma-4-E2B-it` in bf16, under Apache-2.0, with Gemma 4's reasoning parser. Thinking is off, with the model card's sampling, and each call asks for at most $Q = 20$ query rows. It records what Qwen records. Its FLOPs estimate counts the language model's 2.3B parameters and leaves out its per-layer embedding tables, which are only looked up.
