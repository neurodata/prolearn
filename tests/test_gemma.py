"""Gemma is Qwen's model with the checkpoint, defaults and parser swapped.

The calls, retries, chunks and records are Qwen's, which
``tests/test_qwen.py`` covers. These tests check only what Gemma changes.
"""

from __future__ import annotations

import gemma_model
import numpy as np
import pytest
from gemma_model import GemmaModel
from qwen_model import USAGE_FIELDS, QwenModel, Reply

from prolearn.baselines import GemmaClassifier


def test_defaults_are_the_model_cards() -> None:
    """Gemma 4 E2B with thinking off and the card's sampling."""
    gemma = GemmaModel()
    assert gemma.model == "google/gemma-4-E2B-it"
    assert gemma.thinking_budget == 0
    assert (gemma.temperature, gemma.top_p, gemma.top_k) == (1.0, 0.95, 64)
    assert gemma.presence_penalty == 0.0
    request = gemma.request("i,t,x\n1,4,0.5\n")
    assert request["chat_template_kwargs"] == {"enable_thinking": False}
    assert "thinking_token_budget" not in request


def test_the_server_parses_gemma_4s_thinking() -> None:
    """The serve command is Qwen's with Gemma 4's reasoning parser."""
    gemma = GemmaModel(seed=7)
    command = gemma.server_command(8000)
    qwen = QwenModel(model=gemma.model, seed=7).server_command(8000)
    parser = command.index("--reasoning-parser") + 1
    assert command[parser] == "gemma4"
    assert (
        command[:parser] + command[parser + 1 :] == qwen[:parser] + qwen[parser + 1 :]
    )
    assert "--language-model-only" in command


def test_flops_leave_out_the_per_layer_tables_and_size_keeps_them() -> None:
    """FLOPs count 2 per language model parameter per token, without the
    per-layer embedding tables. The model's size counts them."""
    gemma = GemmaModel()
    gemma._usage.add("input_tokens", 100)
    gemma._usage.add("output_tokens", 10)
    assert gemma.count_flops("predict") == 2.0 * gemma_model.LANGUAGE_PARAMETERS * 110
    weights = gemma_model.LANGUAGE_PARAMETERS + gemma_model.PER_LAYER_EMBEDDINGS
    assert gemma.model_size() == (weights, 2 * weights)
    assert GemmaModel(dtype="auto").model_size() is None


def test_the_larger_checkpoints_have_their_own_sizes() -> None:
    """The 12B and 31B count their own parameters and have no per-layer
    tables. A checkpoint the table lacks needs its sizes given."""
    for name, parameters in (
        ("google/gemma-4-12B-it", 11_907_350_320),
        ("google/gemma-4-31B-it", 30_697_345_340),
    ):
        gemma = GemmaModel(model=name)
        assert (gemma.parameters, gemma.per_layer_embeddings) == (parameters, 0)
        assert gemma.model_size() == (parameters, 2 * parameters)
    with pytest.raises(ValueError, match="SIZES"):
        GemmaModel(model="google/gemma-4-E4B-it")
    assert GemmaModel(
        model="google/gemma-4-E4B-it", parameters=1, per_layer_embeddings=2
    ).model_size() == (3, 6)


def test_rows_go_out_in_chunks() -> None:
    """Gemma takes Qwen's cap on query rows per call."""
    seen: list[str] = []

    def answer(prompt: str) -> Reply:
        seen.append(prompt)
        rows = prompt.split("i,t,x\n")[-1].strip().splitlines()
        text = "\n".join(f"{line.split(',')[0]},1" for line in rows)
        return Reply(text, False, dict.fromkeys(USAGE_FIELDS, 0))

    gemma = GemmaModel(max_concurrency=1, max_rows_per_call=2)
    gemma._call_once = answer  # type: ignore[method-assign]
    gemma.fit(np.array([[0.5], [-1.0]]), np.array([1, 0]), np.array([1, 2]))
    labels = gemma.predict(np.zeros((5, 1)), np.arange(3, 8))
    np.testing.assert_array_equal(labels, np.ones(5, dtype=int))
    assert len(seen) == 3


def test_the_classifier_names_its_worker() -> None:
    """The classifier runs baselines/gemma/ with Gemma's defaults, and every
    parameter it sends is one the model takes."""
    clf = GemmaClassifier(seed=3, max_rows_per_call=20)
    assert clf.worker_name == "gemma"
    params = clf._worker_params()
    assert params["model"] == "google/gemma-4-E2B-it"
    assert (params["thinking_budget"], params["top_k"]) == (0, 64)
    assert params["max_rows_per_call"] == 20
    code = GemmaModel.__init__.__code__
    assert set(params) <= set(code.co_varnames[1 : code.co_argcount])
