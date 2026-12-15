# Language Models in Context

The Input and Output lines give each symbol its space. The rest are on {doc}`the notation page <notation>`.

## Algorithm: labeling futures in context

Gives a language model the history as text, and asks it for the labels of one future's rows. The model's parameters never change, and it trains on nothing. Each future is its own call, or each chunk of its rows, so the rows of one future never see another's. Astra, {class}`prolearn.baselines.AstraClassifier`, runs it with OpenAI's GPT-6.2 Astra. Qwen, {class}`prolearn.baselines.QwenClassifier`, and Gemma, {class}`prolearn.baselines.GemmaClassifier`, run it with Qwen3.5-0.8B and Gemma 4 E2B, open-weight models, on a GPU.

A sample keeps its raw step here, as for the context learners: the history $\mathcal D_{1:t}$ holds $\left(s, x_{s}, y_{s}\right)$ for $s = 1, \ldots, t$.

**Input:**

- $\mathcal D_{1:t} \in \mathcal T^{\ast}$: the history
- $\left(t+\Delta, x_{t+\Delta}^{(k)}\right)$ in $\mathbb Z_{>0} \times \mathcal X$, for $k = 1, \ldots, K$ and $\Delta = 1, \ldots, H$: the $K$ futures' query rows
- a language model, for example GPT-6.2 Astra, Qwen3.5-0.8B or Gemma 4 E2B
- $R \in \mathbb Z_{\ge 0}$: the number of retries
- $Q \in \lbrace 1, \ldots, H\rbrace$: the most query rows per call, $H$ unless set

**Output:**

- $\hat y_{t+\Delta}^{(k)} \in \mathcal Y$ for each $k$ and $\Delta$: predicted labels

<!-- step: in_context.learn -->
<!-- step: in_context.chunk -->
<!-- step: in_context.prompt -->
<!-- step: in_context.ask -->
<!-- step: in_context.predict -->

1. **learn:** keep $\mathcal D_{1:t}$. Nothing is trained `# SL: fitting sets parameters. Here it only stores rows`
2. **for** $k = 1, \ldots, K$ **do**
    1. **chunk:** split the $H$ query rows of future $k$, in step order, into consecutive chunks of at most $Q$ rows
    2. **for** each chunk **do**
        1. **prompt:** write as text the task, the rows of $\mathcal D_{1:t}$, and the chunk's query rows, numbered from 1
        2. **for** $r = 0, 1, \ldots, R$ **do**
            1. **ask:** send the prompt to the model, and read each query row's label from its reply, by the row's number
            2. stop if the reply labels at least one query row and no command ran
        3. **end for**
    3. **end for**
    4. **predict:** $\hat y_{t+\Delta}^{(k)}$ is the label read for row $t+\Delta$. A row the last reply to its chunk leaves unlabeled counts as an error
3. **end for**

**Other cases.** At $t = 0$ the history is empty, and the prompt holds only the query rows. Instantaneous risk asks once, with the history $\mathcal D_{1:t-1}$ and the rows of step $t$ as the queries. When a step holds several samples, the history holds a row for each, and a future's query rows are all of its samples over the $H$ steps.

**Text.** The history's rows are `t,x,y`, one sample per line in step order, and the query rows are `i,t,x`, with `i` in $\lbrace 1, \ldots, Q\rbrace$ the row's number in its chunk. Numbers are written to 4 significant figures, and steps as integers. The prompt gives no hint that the rule changes over time. It asks for one line `i,y` per query row, and asks the model to answer without running commands. Each label is matched to its row by `i`, so a model that loses count leaves only the rows it skips unlabeled. A row labeled twice with different labels stays unlabeled. A reply is bad if it has no usable `i,y` line, or if the model ran a command or used another tool.

**Code.** The worker in `baselines/astra/` posts each call to OpenAI's Responses API, with no tools and nothing stored, at most 4 at a time in the runs. The key comes from `$OPENAI_API_KEY`. The worker can also run each call through `codex exec` on a Codex login, which adds Codex's own instructions, about 23k tokens, to every call. A call that fails outright, such as on a rate limit, is not a reply: it is tried again after a wait, and raises after 5 failures in a row, so the run stops and can resume. The model's FLOPs are unknown. Each checkpoint records the tokens, calls, bad replies, unlabeled rows and the dollars they cost at OpenAI's published prices. The comments `# step: in_context.learn`, `# step: in_context.chunk`, `# step: in_context.prompt`, `# step: in_context.ask` and `# step: in_context.predict` mark the steps.

**Qwen.** The worker in `baselines/qwen/` starts a vLLM server on the job's GPU and posts each call to its chat endpoint, at most 4 at a time. The model is `Qwen/Qwen3.5-0.8B` in bf16, under Apache-2.0. Thinking is off, with the model card's sampling for that mode. Each call asks for at most $Q = 20$ query rows. Asked for all $H = 200$ rows of a future at once, a pilot left most rows unlabeled. With thinking on and capped at 2048 tokens, a pilot run wrote no labels: past the cap the model kept reasoning. The retry rule, the prompt and the failure rule are Astra's. Each checkpoint records the tokens, calls, bad replies, unlabeled rows and GPU-seconds. Its FLOPs are an estimate, 2 FLOPs per parameter per token.

**Gemma.** The worker in `baselines/gemma/` is Qwen's with the model swapped: `google/gemma-4-E2B-it` in bf16, under Apache-2.0, with Gemma 4's reasoning parser. Thinking is off, with the model card's sampling, and each call asks for at most $Q = 20$ query rows. It records what Qwen records. Its FLOPs estimate counts the language model's 2.3B parameters and leaves out its per-layer embedding tables, which are only looked up.

## Architectures

prolearn pins no revision for Qwen or Gemma, so a run serves whatever their `main` held. The figures follow the configs on `main` in December 2026. GPT-6.2 Astra is not drawn, since OpenAI does not publish its architecture.

(arch-qwen)=
### Qwen

```{image} architectures/qwen.svg
:alt: Qwen, which reads the history as text and writes a label per query row
:class: schematic
```

*__Figure 1.__ Qwen reads the history as text and writes a label for each query row. (a) prolearn builds one prompt per chunk of at most 20 query rows, and reads one line `i,y` per row from the reply, as in the pseudocode above. (b) Qwen3.5-0.8B stacks six groups of three Gated DeltaNet layers and one gated attention layer. The DeltaNet layers keep a fixed-size state. The attention layers keep a cache that grows with the context. Its sizes come from its [config](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json). {class}`prolearn.baselines.QwenClassifier` wraps it.*

The figure's symbols, with widths from the config and shapes from the [model code](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py):

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $\mathcal D_{1:t} \in \mathcal T^{\ast}$ | the history |
| $n \in \mathbb Z_{>0}$ | a token's place in the prompt and reply |
| $u_{n} \in \mathbb R^{1024}$ | token $n$'s vector between layers |
| $W_{\mathrm{gate}}, W_{\mathrm{up}} \in \mathbb R^{3584 \times 1024}$ | the feedforward layer's input weights |
| $W_{\mathrm{down}} \in \mathbb R^{1024 \times 3584}$ | the feedforward layer's output weights |
| $W_{qkv} \in \mathbb R^{6144 \times 1024}$ | the linear-attention layer's query, key and value weights, 16 heads of 128 each |
| $q_{n}, k_{n}, v_{n}, o_{n} \in \mathbb R^{128}$ | in (d), one head's query, key, value and output |
| $S_{n} \in \mathbb R^{128 \times 128}$ | one head's state after token $n$ |
| $\alpha_{n}, \beta_{n} \in (0, 1)$ | one head's decay and its write rate at token $n$ |
| $W_{a}, W_{b} \in \mathbb R^{16 \times 1024}$, $A, b \in \mathbb R^{16}$ | weights and offsets of the decay and the write rate, one row or entry per head |
| $\delta : \mathbb R^{128 \times 128} \to \mathbb R^{128 \times 128}$ | the delta rule, which takes $S_{n-1}$ to $S_{n}$ given $k_{n}$, $v_{n}$, $\alpha_{n}$ and $\beta_{n}$ |
| $W_{z} \in \mathbb R^{2048 \times 1024}$, $W_{\mathrm{out}} \in \mathbb R^{1024 \times 2048}$ | the linear-attention layer's output gate and output weights |
| $W_{q} \in \mathbb R^{4096 \times 1024}$ | in (e), the query weights, whose second half gives the output gate |
| $W_{k}, W_{v} \in \mathbb R^{512 \times 1024}$, $W_{o} \in \mathbb R^{1024 \times 2048}$ | in (e), the key, value and output weights |
| $q_{n} \in \mathbb R^{256}$, $g_{n} \in (0, 1)^{2048}$ | in (e), one head's query, and the output gate over all 8 heads |
```

(arch-gemma)=
### Gemma

```{image} architectures/gemma.svg
:alt: Gemma 4 E2B, sliding-window and full-attention layers with per-layer embeddings
:class: schematic
```

*__Figure 2.__ Gemma runs the same text protocol as Qwen with another model. Gemma 4 E2B repeats four sliding-window layers and one full-attention layer seven times. Each layer also reads its own per-token embedding. Logits are capped at $z \mapsto 30 \tanh(z / 30)$. Its sizes come from its [config](https://huggingface.co/google/gemma-4-E2B-it/blob/main/config.json). The config also sets `use_double_wide_mlp` and `num_kv_shared_layers`, which the model card does not explain, so the figure prints them without interpreting them. {class}`prolearn.baselines.GemmaClassifier` wraps it.*

The figure's symbols, with widths from the config and shapes from the [model code](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma4/modeling_gemma4.py):

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $\mathcal D_{1:t} \in \mathcal T^{\ast}$ | the history |
| $n \in \mathbb Z_{>0}$ | a token's place in the prompt and reply |
| $u_{n} \in \mathbb R^{1536}$ | token $n$'s vector between layers |
| $p_{n} \in \mathbb R^{256}$ | token $n$'s own input to this layer |
| $z \in \mathbb R^{262144}$ | the next token's raw scores, one per token of the vocabulary |
| $W_{\mathrm{gate}}, W_{\mathrm{up}} \in \mathbb R^{6144 \times 1536}$ | the feedforward layer's input weights, with 12,288 rows in the last 20 layers |
| $W_{\mathrm{down}} \in \mathbb R^{1536 \times 6144}$ | the feedforward layer's output weights, with 12,288 columns in the last 20 layers |
| $W_{g} \in \mathbb R^{256 \times 1536}$, $W_{p} \in \mathbb R^{1536 \times 256}$ | the per-layer input's gate and output weights |
| $d \in \lbrace 256, 512\rbrace$ | a head's width: 256 in sliding-window layers and 512 in full-attention layers |
| $W_{q} \in \mathbb R^{8d \times 1536}$, $W_{o} \in \mathbb R^{1536 \times 8d}$ | the attention's query and output weights, for 8 heads |
| $W_{k}, W_{v} \in \mathbb R^{d \times 1536}$ | the attention's key and value weights, for the one head all queries share |
```
