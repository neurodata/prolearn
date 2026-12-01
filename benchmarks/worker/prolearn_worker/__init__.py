"""The worker's side of the protocol that runs a baseline in its own process.

A baseline that cannot share prolearn's environment runs as a worker: a
script in its own pinned ``uv`` environment under ``benchmarks/<name>/``,
which a :class:`prolearn.benchmarks.WorkerClassifier` starts and talks to
over the worker's standard input and output. This package needs only NumPy,
so each environment pins its own versions of everything else.

Each message is one JSON line, then the arrays it names::

    {"call": "fit", "arrays": {"X": 1234, "y": 96, "t": 96, "classes": 144}}

The line names the call and the byte length of each array, in order. The
arrays follow in NumPy's ``.npy`` format, written and read with
``allow_pickle=False``, so nothing is pickled. A reply has the same form,
with ``"call": "ok"`` or ``"call": "error"``.

A worker script builds its model from the JSON object on its command line
and hands it to :func:`serve`::

    import sys, json
    from prolearn_worker import serve

    serve(MyModel(**json.loads(sys.argv[1])))
"""

from __future__ import annotations

import io
import json
import os
import resource
import sys
import traceback
from typing import IO, Any

import numpy as np

__all__ = ["CALLS", "read_message", "serve", "write_message"]

#: The calls a worker answers, besides ``"close"``.
CALLS = ("fit", "partial_fit", "predict", "predict_proba")


def write_message(
    stream: IO[bytes], call: str, arrays: dict[str, Any], **fields: Any
) -> None:
    """Write one message: its JSON line, then its arrays as ``.npy``.

    Parameters
    ----------
    stream : binary file
        Where to write.
    call : str
        The call, or ``"ok"`` or ``"error"`` for a reply.
    arrays : dict of str to array-like
        The arrays, written in this order. Object arrays are refused.
    **fields
        Other JSON fields of the line, such as ``flops``.
    """
    blobs = {}
    for name, array in arrays.items():
        buffer = io.BytesIO()
        np.save(buffer, np.asarray(array), allow_pickle=False)
        blobs[name] = buffer.getvalue()
    header = {"call": call, **fields, "arrays": {n: len(b) for n, b in blobs.items()}}
    stream.write(json.dumps(header).encode() + b"\n")
    for blob in blobs.values():
        stream.write(blob)
    stream.flush()


def _read_exact(stream: IO[bytes], n: int) -> bytes:
    chunks = []
    while n > 0:
        chunk = stream.read(n)
        if not chunk:
            raise EOFError("the stream ended inside a message")
        chunks.append(chunk)
        n -= len(chunk)
    return b"".join(chunks)


def read_message(stream: IO[bytes]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Read one message written by :func:`write_message`.

    Parameters
    ----------
    stream : binary file
        Where to read.

    Returns
    -------
    header : dict
        The JSON line, with ``call`` and ``arrays``.
    arrays : dict of str to ndarray
        The arrays, by name, in the order written.

    Raises
    ------
    EOFError
        If the stream ends before or inside a message.
    """
    line = stream.readline()
    if not line:
        raise EOFError("the stream ended")
    header = json.loads(line)
    arrays = {}
    for name, n in header["arrays"].items():
        blob = _read_exact(stream, int(n))
        arrays[name] = np.load(io.BytesIO(blob), allow_pickle=False)
    return header, arrays


def peak_rss_bytes() -> int:
    """Return this process's peak resident set size, in bytes."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux kibibytes.
    return int(peak if sys.platform == "darwin" else peak * 1024)


def _answer(
    model: Any, call: str, arrays: dict[str, np.ndarray]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one call on the model, and return the reply's arrays and fields."""
    result = getattr(model, call)(**arrays)
    out: dict[str, Any] = {}
    if call == "predict":
        out["y"] = np.asarray(result)
    elif call == "predict_proba":
        out["proba"] = np.asarray(result, dtype=np.float64)
    fields: dict[str, Any] = {}
    count = getattr(model, "count_flops", None)
    if count is not None:
        flops = count(call, **arrays)
        if flops is not None:
            fields["flops"] = float(flops)
    if call in ("fit", "partial_fit"):
        for name in ("n_updates", "n_iter"):
            value = getattr(model, name, None)
            if value is not None:
                fields[name] = int(value)
        size = getattr(model, "state_bytes", None)
        if size is not None:
            value = size()
            if value is not None:
                fields["state_bytes"] = int(value)
    fields["peak_rss_bytes"] = peak_rss_bytes()
    return out, fields


def serve(
    model: Any, stdin: IO[bytes] | None = None, stdout: IO[bytes] | None = None
) -> None:
    """Answer calls on ``model`` until ``"close"`` or the end of input.

    The model has ``fit``, ``partial_fit``, ``predict`` and
    ``predict_proba``, each taking the message's arrays as keyword
    arguments: ``X``, ``t``, and for the training calls ``y`` and
    ``classes`` when sent. ``predict`` returns labels and ``predict_proba``
    one column per class. Optional members add to each reply:

    - ``count_flops(call, **arrays)`` returns the call's FLOPs from the
      baseline's profiling run, or None. The parent labels them estimated.
    - ``state_bytes()`` returns the size of the model's state after a
      training call, or None.
    - ``n_updates`` and ``n_iter`` give the parameter updates and epochs
      after a training call.

    Every reply carries the worker's peak RSS. An exception in a call is
    sent back as an ``"error"`` reply with its type, message and traceback,
    and the worker keeps serving.

    While it serves, the process's file descriptor 1 points at its standard
    error, so a library that prints cannot corrupt the protocol.

    Parameters
    ----------
    model : object
        The baseline's model.
    stdin, stdout : binary file, optional
        The streams to use. By default, the process's standard input and
        a private copy of its standard output.
    """
    if stdout is None:
        stdout = os.fdopen(os.dup(1), "wb")
        os.dup2(2, 1)
        sys.stdout = sys.stderr
    if stdin is None:
        stdin = sys.stdin.buffer
    while True:
        try:
            header, arrays = read_message(stdin)
        except EOFError:
            return
        call = header.get("call")
        if call == "close":
            write_message(stdout, "ok", {})
            return
        try:
            if call not in CALLS:
                raise ValueError(f"unknown call {call!r}")
            out, fields = _answer(model, call, arrays)
        except Exception as error:
            write_message(
                stdout,
                "error",
                {},
                type=type(error).__name__,
                message=str(error),
                traceback=traceback.format_exc(),
            )
            continue
        write_message(stdout, "ok", out, **fields)
