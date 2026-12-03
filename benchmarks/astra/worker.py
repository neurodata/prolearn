"""GPT-6.2 Astra, labeling each future in context, as a prolearn worker.

:mod:`astra_model` holds the model. This script claims standard output for
the protocol, builds the model from the JSON object on its command line and
serves it.
"""

from __future__ import annotations

import json
import sys

from prolearn_worker import claim_stdout, serve

claim_stdout()

from astra_model import AstraModel  # noqa: E402

if __name__ == "__main__":
    serve(AstraModel(**json.loads(sys.argv[1])))
