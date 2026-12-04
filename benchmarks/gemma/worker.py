"""Gemma 4 E2B, labeling each future in context, as a prolearn worker.

:mod:`gemma_model` holds the model, which is Qwen's from
``benchmarks/qwen/qwen_model.py`` with the model swapped, and so shares
Astra's prompt, reply format and retry rule. This script claims standard
output for the protocol, puts Astra's and Qwen's folders on the import path,
builds the model from the JSON object on its command line and serves it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from prolearn_worker import claim_stdout, serve

claim_stdout()

# astra_model and qwen_model need only NumPy, so they import here as they do
# in the tests.
BENCHMARKS = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(BENCHMARKS / "astra"), str(BENCHMARKS / "qwen")]

from gemma_model import GemmaModel  # noqa: E402

if __name__ == "__main__":
    serve(GemmaModel(**json.loads(sys.argv[1])))
