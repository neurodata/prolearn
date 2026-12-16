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

(lm-layer)=
### Inside a layer

Qwen and Gemma are both stacks of layers, and each layer has two parts. Attention carries information from earlier tokens to token $r$. Then a feedforward network works on token $r$ alone. Each part adds its result to the token's vector. Attention turns $z_{r}$ into $z_{r}^{\prime}$, as below, and the feedforward network turns that into

$$
z_{r}^{\prime\prime} = z_{r}^{\prime} + W_{3} \left(a(W_{1} u_{r}) \odot W_{2} u_{r}\right), \quad u_{r} = \mathrm{RMSNorm}(z_{r}^{\prime})
$$

where $a$ is a smooth version of the ReLU, and $\odot$ multiplies elementwise.

```{image} architectures/lm_layer.svg
:alt: One layer of a language model, with attention that reads earlier tokens and a feedforward network on one token
:class: schematic
```

*One layer, for token $r$. Gemma's layers also have norms after each part, and a third part that reads the layer's own vector for the token.*

The layers are named for their kind of attention. In each kind, token $r$ makes three vectors from $\mathrm{RMSNorm}(z_{r})$: a query $q_{r}$, a key $k_{r}$ and a value $v_{r}$. The query says what token $r$ looks for, the key what it offers to later tokens, and the value what they receive. The steps below are for one head. With several, $W_{O}$ joins what they read.

**Full attention (Gemma)** reads every token so far. It is {ref}`the Transformer's attention <attention-block>`, run for every token:

> **for** $r = 1, \ldots, N$ **do** `# every token of a text of N tokens`
>
> 1. **for** $r' = 1, \ldots, r$ **do** `# every token so far`
>     - **compare:** $\tilde \alpha_{r'} \gets \exp(c \, q_{r}^{\top} k_{r'})$ `# c is a fixed scale`
>
>     **end for**
> 2. **normalize:** $\alpha_{r'} \gets \tilde \alpha_{r'} \, / \, \sum_{r''} \tilde \alpha_{r''}$ for each $r'$
> 3. **average:** $z_{r}^{\prime} \gets z_{r} + W_{O} \sum_{r'} \alpha_{r'} v_{r'}$
>
> **end for**

Both loops run over the same text, so it takes about $N^{2} / 2$ comparisons, the quadratic cost of attention. The layer keeps every key and value.

**Sliding-window attention (Gemma)** takes the same steps, but its inner loop runs over the latest 512 tokens only. Its cost per token stops growing at 512 comparisons, but it cannot see further back. The full-attention layers carry what is older.

**Gated attention (Qwen)** is full attention with a gate in the third step, which lets token $r$ turn down what it read:

> 3. **average:** $z_{r}^{\prime} \gets z_{r} + W_{O} \left(\sigma(W_{\mathrm{g}} \, \mathrm{RMSNorm}(z_{r})) \odot \sum_{r'} \alpha_{r'} v_{r'}\right)$ `# sigma is the logistic function, so the gate is between 0 and 1`

**Linear attention (Qwen)**, which the model card calls Gated DeltaNet, has no inner loop: it compares token $r$ with no other token. It keeps one matrix $M \in \mathbb R^{128 \times 128}$, which stores values under keys. Each token updates it, as each step updates {doc}`a GRU's <gru>` state:

> 1. **fade:** $\tilde M \gets \gamma_{r} M$ `# token r sets gamma_r, between 0 and 1`
> 2. **write:** $M \gets \tilde M + \beta_{r} \, k_{r} (v_{r} - \tilde M^{\top} k_{r})^{\top}$ `# token r sets beta_r, between 0 and 1`
> 3. **read:** $z_{r}^{\prime} \gets z_{r} + W_{O} M^{\top} q_{r}$

The write step looks up what the matrix returns for the key $k_{r}$, and moves it toward $v_{r}$ by the share $\beta_{r}$. The cost per token is fixed, so over the text it is linear, which gives the layer its name. The matrix has a fixed size, so it cannot hold every token exactly. The steps leave out a gate on the output, and a short convolution that mixes each query, key and value with those of the 3 tokens before.

**The other boxes** in the figures below are:

- *look up a vector per token*: a table with one learned vector for each token in the vocabulary
- *output weights, softmax*: the same table again. The product of the last $z$ with each token's vector scores that token, and the softmax turns the scores into probabilities of the next token
- *a vector per layer*, in Gemma: a second, smaller vector of each token for each layer, so every layer can look up the token again
- $30 \tanh(\cdot / 30)$, in Gemma: keeps each score between -30 and 30, as the 15 does in {doc}`the Transformer <transformer>`

These follow the [Qwen](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py) and [Gemma](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma4/modeling_gemma4.py) code in `transformers`. The experiments run the models in vLLM, whose code is not traced here.

(arch-qwen)=
### Qwen

```{image} architectures/qwen.svg
:alt: Qwen3.5-0.8B, six groups of three linear-attention layers and one gated attention layer
:class: schematic
```

*Qwen3.5-0.8B repeats three linear-attention layers and one gated attention layer six times. {ref}`Inside a layer <lm-layer>` defines both kinds. Blue boxes show what each keeps. Its vectors have width 1,024, for 248,320 tokens, and the output weights are the same table. Sizes come from its [config](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json). The experiments turn its thinking off, and sample with temperature 0.7, top-p 0.8, top-k 20 and presence penalty 1.5. {class}`prolearn.baselines.QwenClassifier` wraps it.*

(arch-gemma)=
### Gemma

```{image} architectures/gemma.svg
:alt: Gemma 4 E2B, seven groups of four sliding-window layers and one full-attention layer, each with its own vector per token
:class: schematic
```

*Gemma 4 E2B repeats four sliding-window layers and one full-attention layer seven times. {ref}`Inside a layer <lm-layer>` defines both kinds. Blue boxes show the keys and values each reads. The first 15 layers make their own. The last 20 reuse those of layer 14, for a sliding window, or layer 15, for full attention, and their feedforward networks are twice as wide. Each layer also reads its own vector for each token, of width 256. The token vectors have width 1,536, for 262,144 tokens, and the output weights are the same table. A scaled tanh caps the scores at 30 in size. Sizes come from its [config](https://huggingface.co/google/gemma-4-E2B-it/blob/main/config.json). The experiments turn its thinking off, and sample with temperature 1.0, top-p 0.95 and top-k 64. {class}`prolearn.baselines.GemmaClassifier` wraps it.*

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
