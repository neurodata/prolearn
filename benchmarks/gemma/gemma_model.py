"""Gemma 4 E2B, labeling each future in context, on a local vLLM server.

This module needs only NumPy, so the tests import it without vLLM.

The model is Qwen's, from ``qwen_model``, with the model swapped: the same
prompt, reply format, retry rule, server and records. The server parses
Gemma 4's thinking instead of Qwen3's. Thinking is off by default, and the
sampling is the model card's.

Gemma 4 E2B gives each decoder layer its own embedding of each token. These
per-layer tables are only looked up, so the FLOPs estimate leaves them out,
as it leaves out the vision and audio encoders, which a text-only server
never runs. The model's size counts the tables, since they are weights the
server holds.
"""

from __future__ import annotations

from collections.abc import Sequence

from qwen_model import DTYPE_BYTES, QwenModel

# Counted from google/gemma-4-E2B-it's safetensors header on 2026-12-04. The
# language model without its per-layer embedding tables: its layers
# (1,882,222,115), its token embedding (402,653,184), which also gives the
# output's logits, and the per-layer projection and norms (13,764,352).
LANGUAGE_PARAMETERS = 2_298_639_651
# The per-layer embedding tables, looked up and never multiplied.
PER_LAYER_EMBEDDINGS = 2_348_810_240


class GemmaModel(QwenModel):
    """Gemma 4 E2B's labels for each future, from the history in context.

    Parameters
    ----------
    model : str, default="google/gemma-4-E2B-it"
        The Hugging Face checkpoint vLLM serves.
    thinking_budget : int, default=0
        The most thinking tokens per call. Zero turns thinking off.
    temperature, top_p, top_k, presence_penalty : float, int
        The sampling settings. By default the model card's: 1.0, 0.95 and
        64, with no presence penalty.
    parameters : int, default=2298639651
        The language model's parameters without its per-layer embedding
        tables, for the FLOPs estimate.
    per_layer_embeddings : int, default=2348810240
        The per-layer embedding tables' parameters, counted in the model's
        size but not its FLOPs.
    seed, n_retries, n_failures, backoff, call_timeout, max_concurrency, \
max_rows_per_call, dtype, max_model_len, vllm, start_timeout, server_args, \
api_base
        As for :class:`qwen_model.QwenModel`.
    """

    def __init__(
        self,
        model: str = "google/gemma-4-E2B-it",
        thinking_budget: int = 0,
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 64,
        presence_penalty: float = 0.0,
        seed: int = 0,
        n_retries: int = 2,
        n_failures: int = 5,
        backoff: float = 30.0,
        call_timeout: float = 1800.0,
        max_concurrency: int = 4,
        max_rows_per_call: int | None = None,
        parameters: int = LANGUAGE_PARAMETERS,
        per_layer_embeddings: int = PER_LAYER_EMBEDDINGS,
        dtype: str = "bfloat16",
        max_model_len: int | None = None,
        vllm: str = "vllm",
        start_timeout: float = 1800.0,
        server_args: Sequence[str] = (),
        api_base: str | None = None,
        constrain_reply: bool = False,
        prompt_hint: str | None = None,
        max_num_seqs: int | None = None,
    ) -> None:
        super().__init__(
            model=model,
            thinking_budget=thinking_budget,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            presence_penalty=presence_penalty,
            seed=seed,
            n_retries=n_retries,
            n_failures=n_failures,
            backoff=backoff,
            call_timeout=call_timeout,
            max_concurrency=max_concurrency,
            max_rows_per_call=max_rows_per_call,
            parameters=parameters,
            dtype=dtype,
            max_model_len=max_model_len,
            vllm=vllm,
            start_timeout=start_timeout,
            server_args=server_args,
            api_base=api_base,
            constrain_reply=constrain_reply,
            prompt_hint=prompt_hint,
            max_num_seqs=max_num_seqs,
        )
        self.per_layer_embeddings = per_layer_embeddings

    def server_command(self, port: int) -> list[str]:
        """The ``vllm serve`` command, text only, with Gemma 4's reasoning parser."""
        command = super().server_command(port)
        command[command.index("--reasoning-parser") + 1] = "gemma4"
        return command

    def model_size(self) -> tuple[int, int] | None:
        """Return the language model's weights, with the per-layer tables, and
        their bytes in ``dtype``.

        None for a ``dtype`` whose size is not known here, such as "auto".
        """
        if self.dtype not in DTYPE_BYTES:
            return None
        weights = self.parameters + self.per_layer_embeddings
        return weights, weights * DTYPE_BYTES[self.dtype]
