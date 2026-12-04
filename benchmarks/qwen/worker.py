"""Qwen3.5-0.8B, labeling each future in context, as a prolearn worker.

:mod:`qwen_model` holds the model, which shares Astra's prompt, reply
format and retry rule from ``benchmarks/astra/astra_model.py``. This script
claims standard output for the protocol, puts Astra's folder on the import
path, builds the model from the JSON object on its command line and serves
it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from prolearn_worker import claim_stdout, serve

claim_stdout()

# astra_model needs only NumPy, so it imports here as it does in the tests.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "astra"))

from qwen_model import QwenModel  # noqa: E402

if __name__ == "__main__":
    serve(QwenModel(**json.loads(sys.argv[1])))
