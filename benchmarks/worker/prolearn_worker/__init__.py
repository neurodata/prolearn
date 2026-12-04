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

A worker script claims standard output first, before it imports anything
that might print, then builds its model from the JSON object on its command
line and hands it to :func:`serve`::

    import json, sys
    from prolearn_worker import claim_stdout, serve

    claim_stdout()
    import heavy_library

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

__all__ = [
    "CALLS",
    "claim_stdout",
    "encode_message",
    "peak_rss_bytes",
    "read_message",
    "serve",
    "write_message",
]

#: The calls a worker answers, besides ``"close"``.
CALLS = ("fit", "partial_fit", "predict", "predict_proba")

_channel: IO[bytes] | None = None


def claim_stdout() -> IO[bytes]:
    """Keep standard output for the protocol, and send all else to stderr.

    File descriptor 1 and ``sys.stdout`` then point at standard error, so a
    library that prints, from Python or from C, cannot corrupt a message.
    Call it before importing anything that might print. Later calls return
    the same stream.

    Returns
    -------
    binary file
        A private copy of the original standard output.
    """
    global _channel
    if _channel is None:
        _channel = os.fdopen(os.dup(1), "wb")
        os.dup2(2, 1)
        # Text printed before the claim leaves Python's buffer for stderr.
        sys.stdout.flush()
        sys.stdout = sys.stderr
    return _channel


def encode_message(call: str, arrays: dict[str, Any], **fields: Any) -> bytes:
    """Encode one message: its JSON line, then its arrays as ``.npy``.

    Parameters
    ----------
    call : str
        The call, or ``"ok"`` or ``"error"`` for a reply.
    arrays : dict of str to array-like
        The arrays, in this order. An object array raises ``ValueError``.
    **fields
        Other JSON fields of the line, such as ``flops``.

    Returns
    -------
    bytes
        The message.
    """
    blobs = {}
    for name, array in arrays.items():
        buffer = io.BytesIO()
        np.save(buffer, np.asarray(array), allow_pickle=False)
        blobs[name] = buffer.getvalue()
    header = {"call": call, **fields, "arrays": {n: len(b) for n, b in blobs.items()}}
    return json.dumps(header).encode() + b"\n" + b"".join(blobs.values())


def write_message(
    stream: IO[bytes], call: str, arrays: dict[str, Any], **fields: Any
) -> None:
    """Write one message, as :func:`encode_message` encodes it.

    Parameters
    ----------
    stream : binary file
        Where to write.
    call : str
        The call, or ``"ok"`` or ``"error"`` for a reply.
    arrays : dict of str to array-like
        The arrays, in this order.
    **fields
        Other JSON fields of the line.
    """
    stream.write(encode_message(call, arrays, **fields))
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
    ValueError
        If the line is not an object with an ``arrays`` object, or an array
        cannot be read without pickle.
    """
    line = stream.readline()
    if not line:
        raise EOFError("the stream ended")
    header = json.loads(line)
    if not isinstance(header, dict) or not isinstance(header.get("arrays"), dict):
        raise ValueError("a message's line must be an object with an 'arrays' object")
    arrays = {}
    for name, n in header["arrays"].items():
        size = int(n)
        if size < 0:
            raise ValueError(f"array {name!r} has a negative byte length")
        blob = _read_exact(stream, size)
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
        size = getattr(model, "model_size", None)
        if size is not None:
            value = size()
            if value is not None:
                fields["parameters"], fields["model_bytes"] = map(int, value)
    usage = getattr(model, "usage", None)
    if usage is not None:
        fields["usage"] = {str(k): float(v) for k, v in usage().items()}
    rss = peak_rss_bytes()
    extra = getattr(model, "peak_memory", None)
    if extra is not None:
        children, device = extra()
        if children is not None:
            rss += int(children)
        if device is not None:
            fields["device_peak_bytes"] = int(device)
    fields["peak_rss_bytes"] = rss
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
    - ``model_size()`` returns the weights prediction reads and their bytes
      as stored, as a pair, after a training call, or None.
    - ``n_updates`` and ``n_iter`` give the parameter updates and epochs
      after a training call.
    - ``usage()`` returns counts summed over the model's life, such as the
      tokens and dollars of a hosted model's calls. Every reply carries them.
    - ``peak_memory()`` returns the peak RSS of processes the model started,
      such as a server, which adds to the worker's own, and the peak device
      memory they hold, as a pair, either of them None. Every reply carries
      them.

    Every reply carries the worker's peak RSS. An exception in a call, or
    a result that cannot be sent without pickle, is sent back as an
    ``"error"`` reply with its type, message and traceback, and the worker
    keeps serving.

    It calls :func:`claim_stdout`, if the script has not, so a library that
    prints cannot corrupt the protocol.

    Parameters
    ----------
    model : object
        The baseline's model.
    stdin, stdout : binary file, optional
        The streams to use. By default, the process's standard input and
        a private copy of its standard output.
    """
    if stdout is None:
        stdout = claim_stdout()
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
            # Encoded here, so a result that cannot be sent is an error reply.
            reply = encode_message("ok", out, **fields)
        except Exception as error:
            reply = encode_message(
                "error",
                {},
                type=type(error).__name__,
                message=str(error),
                traceback=traceback.format_exc(),
                peak_rss_bytes=peak_rss_bytes(),
            )
        stdout.write(reply)
        stdout.flush()
