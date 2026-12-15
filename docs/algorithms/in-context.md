# Language Models in Context

## Algorithm: labeling futures in context

Gives a language model the history as text, and asks it for the labels of one future's rows. The model's parameters never change, and it trains on nothing. Each future is its own call, or each chunk of its rows, so the rows of one future never see another's. Astra, {class}`prolearn.baselines.AstraClassifier`, runs it with OpenAI's GPT-6.2 Astra. Qwen, {class}`prolearn.baselines.QwenClassifier`, and Gemma, {class}`prolearn.baselines.GemmaClassifier`, run it with Qwen3.5-0.8B and Gemma 4 E2B, open-weight models, on a GPU.

**Input:**

- $\mathcal D_{1:t}$, a sequence in $\mathbb Z_{>0} \times \mathcal X \times \mathcal Y$: the history, $\left(s, x_{s}, y_{s}\right)$ for $s = 1, \ldots, t$, with inputs in $\mathcal X \subseteq \mathbb R^{P}$ and labels in a finite set $\mathcal Y$
- $\left(t+\Delta, x_{t+\Delta}^{(k)}\right)$ in $\mathbb Z_{>0} \times \mathcal X$, for $k = 1, \ldots, K$ and $\Delta = 1, \ldots, H$: the query rows of $K$ futures, each $H$ steps long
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

(arch-gemma)=
### Gemma

```{image} architectures/gemma.svg
:alt: Gemma 4 E2B, sliding-window and full-attention layers with per-layer embeddings
:class: schematic
```

*__Figure 2.__ Gemma runs the same text protocol as Qwen with another model. Gemma 4 E2B repeats four sliding-window layers and one full-attention layer seven times. Each layer also reads its own per-token embedding. A scaled tanh caps the scores at 30 in size. Its sizes come from its [config](https://huggingface.co/google/gemma-4-E2B-it/blob/main/config.json). The config also sets `use_double_wide_mlp` and `num_kv_shared_layers`, which the model card does not explain, so the figure prints them without interpreting them. {class}`prolearn.baselines.GemmaClassifier` wraps it.*
