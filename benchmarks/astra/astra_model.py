"""GPT-6.2 Astra, labeling each future in context.

This module needs only NumPy, so the tests import it without the worker.

The model reads the history as rows of a step, an input and a label, then
one future's rows of a step and an input, each numbered by ``i``, and
answers with an ``i,y`` line for each of them. Nothing is trained, and no
weights change. Each future is its own call, so one future's rows never see
another's. With ``max_rows_per_call``, a future's rows go out in chunks of at
most that many, one call each. The calls go to OpenAI's Responses API, or
through ``codex exec`` on the caller's Codex login, at most
``max_concurrency`` at a time.

Each label is matched to its row by ``i``. A row the reply skips, or labels
twice with different labels, stays unlabeled. A reply is bad when it has no
usable ``i,y`` line, or when the model ran a command or used any other tool.
A bad reply is asked again, up to ``n_retries`` times. A row unlabeled in
the last reply gets a label outside the classes, so it counts as an error.
A call that fails outright, such as on a rate limit or a lost connection,
is not a reply: it waits and tries again, and raises after ``n_failures``
failures in a row, so the run stops and can resume.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# The items of a reply that are not tool use: the answer and the reasoning.
ANSWER_ITEMS = frozenset({"agent_message", "reasoning"})
# The usage fields `codex exec --json` reports at the end of each turn.
USAGE_FIELDS = (
    "input_tokens",
    "cached_input_tokens",
    "cache_write_input_tokens",
    "output_tokens",
    "reasoning_output_tokens",
)
# One line of a reply: a query row's number i and its label y.
LABEL = re.compile(r"^\s*(\d+)\s*,\s*([01])\s*$")


def format_number(value: float) -> str:
    """Write a number to 4 significant figures, as every prompt does."""
    return f"{value:.4g}"


def build_prompt(
    history_X: np.ndarray,
    history_y: np.ndarray,
    history_t: np.ndarray,
    query_X: np.ndarray,
    query_t: np.ndarray,
    hint: str | None = None,
) -> str:
    """Write the task: the history's rows, then the rows to label.

    Parameters
    ----------
    history_X : ndarray of shape (n_history, n_features)
        The inputs seen so far.
    history_y : ndarray of shape (n_history,)
        Their labels, as 0 or 1.
    history_t : ndarray of shape (n_history,)
        Their steps.
    query_X : ndarray of shape (n_queries, n_features)
        The inputs to label.
    query_t : ndarray of shape (n_queries,)
        Their steps.

    Returns
    -------
    str
        The prompt.
    """
    n_features = query_X.shape[1]
    names = ["x"] if n_features == 1 else [f"x{j + 1}" for j in range(n_features)]

    def row(step: int, inputs: np.ndarray) -> str:
        return ",".join([str(int(step)), *(format_number(v) for v in inputs)])

    inputs_named = " and ".join(names) if n_features <= 2 else ", ".join(names)
    lines = [
        f"Each row below is one sample: its time step t, its input {inputs_named}, "
        "and its label y, which is 0 or 1.",
        "",
    ]
    if hint:
        lines += [hint, ""]
    if history_t.size:
        lines.append(",".join(["t", *names, "y"]))
        lines.extend(
            f"{row(s, x)},{int(label)}"
            for s, x, label in zip(history_t, history_X, history_y, strict=True)
        )
    else:
        lines.append("No samples have been seen yet.")
    lines += [
        "",
        f"Give the label y of each of the {query_t.size} rows below, which are "
        "numbered by i. Answer with one line per row, i,y: the row's number "
        "and its label, 0 or 1, and nothing else. Answer directly: do not run "
        "commands or use tools.",
        "",
        ",".join(["i", "t", *names]),
    ]
    lines.extend(
        f"{i},{row(s, x)}"
        for i, (s, x) in enumerate(zip(query_t, query_X, strict=True), start=1)
    )
    return "\n".join(lines) + "\n"


def parse_labels(text: str, n_rows: int) -> np.ndarray | None:
    """Read each row's label from the reply's ``i,y`` lines, by its number.

    Lines of any other form, and numbers outside 1 to ``n_rows``, are
    ignored. A row the reply skips, or gives two different labels, stays
    unlabeled, as -1.

    Returns
    -------
    ndarray of shape (n_rows,) or None
        Each row's label, 0 or 1, or -1 where it has none. None when the
        reply has no usable line, which makes it bad.
    """
    labels = np.full(n_rows, -1, dtype=np.int64)
    seen: dict[int, set[int]] = {}
    for line in text.splitlines():
        match = LABEL.match(line)
        if match is None:
            continue
        i, label = int(match.group(1)), int(match.group(2))
        if 1 <= i <= n_rows:
            seen.setdefault(i, set()).add(label)
    if not seen:
        return None
    for i, found in seen.items():
        if len(found) == 1:
            labels[i - 1] = found.pop()
    return labels


@dataclass
class Reply:
    """What one call of ``codex exec`` returned."""

    text: str | None
    used_tools: bool
    usage: dict[str, int]
    failed: str | None = None


def read_events(stdout: str) -> Reply:
    """Read the events `codex exec --json` printed, one JSON object per line.

    The answer is the last agent message. Any completed item other than an
    agent message or reasoning, such as a command, a file change, a web
    search or an MCP tool call, marks the reply as having used tools. A turn
    that fails, or that never completes, marks the call failed. An ``error``
    event alone does not: codex sends one each time it reconnects, as after a
    rate limit, and the turn may still complete.
    """
    text = None
    used_tools = False
    usage = dict.fromkeys(USAGE_FIELDS, 0)
    completed = False
    failed = None
    error = None
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind = event.get("type")
        if kind in ("item.started", "item.completed", "item.updated"):
            item = event.get("item") or {}
            if item.get("type") not in ANSWER_ITEMS:
                used_tools = True
            elif kind == "item.completed" and item.get("type") == "agent_message":
                text = item.get("text")
        elif kind == "turn.completed":
            completed = True
            for name in USAGE_FIELDS:
                usage[name] += int((event.get("usage") or {}).get(name) or 0)
        elif kind == "turn.failed":
            failed = json.dumps(event)[:500]
        elif kind == "error":
            error = json.dumps(event)[:500]
    if failed is None and not completed:
        failed = f"the turn never completed: {error or 'no error event'}"
    return Reply(text, used_tools, usage, failed)


def error_kind(body: bytes) -> str:
    """The type and code of an API error body, or ``"unreadable"``.

    Only these two short fields leave the body, so a body that echoes the
    request's headers cannot carry the key into a message.
    """
    try:
        error = json.loads(body).get("error") or {}
        parts = [str(error.get(field)) for field in ("type", "code")]
    except (AttributeError, TypeError, ValueError):
        return "unreadable"
    return "/".join(p if re.fullmatch(r"[a-z_]{1,40}", p) else "?" for p in parts)


def read_response(response: dict[str, Any]) -> Reply:
    """Read a Responses API response: its text, any tool use and its usage.

    The answer is the text of the output's messages. An output item other
    than a message or reasoning marks the reply as having used tools, which
    a request without tools should never have. A response that is not
    completed, such as one cut off at its output limit, fails the call.
    """
    texts = []
    used_tools = False
    for item in response.get("output") or []:
        kind = item.get("type")
        if kind == "message":
            texts.extend(
                part.get("text", "")
                for part in item.get("content") or []
                if part.get("type") == "output_text"
            )
        elif kind != "reasoning":
            used_tools = True
    usage = response.get("usage") or {}
    counts = dict.fromkeys(USAGE_FIELDS, 0)
    counts["input_tokens"] = int(usage.get("input_tokens") or 0)
    counts["cached_input_tokens"] = int(
        (usage.get("input_tokens_details") or {}).get("cached_tokens") or 0
    )
    counts["output_tokens"] = int(usage.get("output_tokens") or 0)
    counts["reasoning_output_tokens"] = int(
        (usage.get("output_tokens_details") or {}).get("reasoning_tokens") or 0
    )
    status = response.get("status")
    failed = None if status == "completed" else f"status {status!r}"
    return Reply("\n".join(texts) if texts else None, used_tools, counts, failed)


@dataclass
class Usage:
    """Tokens, calls and dollars, summed over the worker's life."""

    totals: dict[str, float] = field(
        default_factory=lambda: dict.fromkeys(
            (
                *USAGE_FIELDS,
                "api_calls",
                "bad_replies",
                "failed_calls",
                "unlabeled_samples",
                "api_dollars",
            ),
            0,
        )
    )

    def add(self, name: str, value: float) -> None:
        """Add ``value`` to the count ``name``."""
        self.totals[name] += value


class AstraModel:
    """GPT-6.2 Astra's labels for each future, from the history in context.

    Parameters
    ----------
    model : str, default="gpt-6.2-astra"
        The model that ``codex exec`` runs.
    reasoning_effort : str, default="low"
        Its reasoning effort.
    n_retries : int, default=2
        How many times a bad reply is asked again.
    n_failures : int, default=5
        How many failed calls in a row make it raise. After each failure
        before that, it waits ``backoff`` seconds, then twice that, and so on,
        and tries again.
    backoff : float, default=30.0
        The first wait after a failed call, in seconds.
    call_timeout : float, default=1800.0
        The seconds one call may take before it counts as failed.
    max_concurrency : int, default=8
        How many calls run at once.
    prices : dict, optional
        Dollars per million tokens of each kind: ``input``, ``cached_input``,
        ``cache_write`` and ``output``. By default, OpenAI's standard prices
        for ``gpt-6.2-astra`` on 2026-12-02, for requests under 272K input
        tokens. Reasoning tokens are billed as output, and are counted in
        ``output_tokens``.
    backend : {"api", "codex"}, default="api"
        How calls reach the model. ``"api"`` posts to OpenAI's Responses API
        at ``api_base`` with the key in ``$OPENAI_API_KEY``, with no tools.
        ``"codex"`` runs ``codex exec`` on the caller's Codex login, which
        adds Codex's own instructions, about 23k tokens, to every call.
    api_base : str, default="https://api.openai.com/v1"
        The API's address, for the ``"api"`` backend.
    codex : str, default="codex"
        The ``codex`` command, for the ``"codex"`` backend.
    max_rows_per_call : int, optional
        The most query rows one call asks for. A future with more rows goes
        out in consecutive chunks of at most this many, each its own prompt
        with its rows numbered from 1, and its own retries. By default each
        future is one call.
    """

    def __init__(
        self,
        model: str = "gpt-6.2-astra",
        reasoning_effort: str = "low",
        n_retries: int = 2,
        n_failures: int = 5,
        backoff: float = 30.0,
        call_timeout: float = 1800.0,
        max_concurrency: int = 8,
        prices: dict[str, float] | None = None,
        backend: str = "api",
        api_base: str = "https://api.openai.com/v1",
        codex: str = "codex",
        max_rows_per_call: int | None = None,
    ) -> None:
        if backend not in ("api", "codex"):
            raise ValueError(f"backend must be 'api' or 'codex', not {backend!r}")
        if max_rows_per_call is not None and (
            isinstance(max_rows_per_call, bool)
            or not isinstance(max_rows_per_call, (int, np.integer))
            or max_rows_per_call < 1
        ):
            raise ValueError(
                f"max_rows_per_call must be an integer of at least 1 or None, "
                f"not {max_rows_per_call!r}"
            )
        self.max_rows_per_call = max_rows_per_call
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.n_retries = n_retries
        self.n_failures = n_failures
        self.backoff = backoff
        self.call_timeout = call_timeout
        self.max_concurrency = max_concurrency
        self.prices = prices or {
            "input": 8.0,
            "cached_input": 0.4,
            "cache_write": 10.0,
            "output": 40.0,
        }
        self.backend = backend
        self.api_base = api_base.rstrip("/")
        self.codex = codex
        self.classes: np.ndarray = np.arange(2)
        self.history_X = np.zeros((0, 0))
        self.history_y = np.zeros(0, dtype=np.int64)
        self.history_t = np.zeros(0, dtype=np.int64)
        self._usage = Usage()
        self._fitted = False

    # The history.

    def _check(self, X: Any, t: Any) -> tuple[np.ndarray, np.ndarray]:
        inputs = np.asarray(X, dtype=np.float64)
        steps = np.asarray(t, dtype=np.int64)
        if inputs.ndim != 2 or steps.shape != (inputs.shape[0],):
            raise ValueError("X must be two-dimensional, with one step per row")
        return inputs, steps

    def fit(self, X: Any, y: Any, t: Any, classes: Any = None) -> None:
        """Keep these samples as the history, in place of any before."""
        inputs, steps = self._check(X, t)
        self.classes = np.unique(np.asarray(y if classes is None else classes))
        if self.classes.size != 2:
            raise ValueError("Astra labels exactly two classes")
        self.history_X = inputs[:0]
        self.history_y = np.zeros(0, dtype=np.int64)
        self.history_t = steps[:0]
        self._fitted = True
        self._extend(inputs, y, steps)

    def partial_fit(self, X: Any, y: Any, t: Any, classes: Any = None) -> None:
        """Add these samples to the history."""
        inputs, steps = self._check(X, t)
        if not self._fitted:
            self.fit(inputs, y, steps, classes)
            return
        self._extend(inputs, y, steps)

    def _extend(self, inputs: np.ndarray, y: Any, steps: np.ndarray) -> None:
        # step: in_context.learn
        labels = np.asarray(y)
        if not np.all(np.isin(labels, self.classes)):
            raise ValueError("y has a label outside classes")
        t = np.concatenate([self.history_t, steps])
        if np.any(np.diff(t) < 0):
            raise ValueError("the history's steps must not decrease")
        self.history_X = np.concatenate(
            [self.history_X.reshape(-1, inputs.shape[1]), inputs]
        )
        self.history_y = np.concatenate(
            [self.history_y, (labels == self.classes[1]).astype(np.int64)]
        )
        self.history_t = t

    # The calls.

    def _command(self) -> list[str]:
        return [
            self.codex,
            "exec",
            "--model",
            self.model,
            "-c",
            f"model_reasoning_effort={json.dumps(self.reasoning_effort)}",
            "--ephemeral",
            "--ignore-user-config",
            "--ignore-rules",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "--json",
            "-",
        ]

    def _call_once(self, prompt: str) -> Reply:
        """Make one call through the chosen backend."""
        if self.backend == "api":
            return self._call_api(prompt)
        return self._call_codex(prompt)

    def _call_api(self, prompt: str) -> Reply:
        """Post the prompt to the Responses API, with no tools and no storage.

        A status of 408, 409, 429 or 5xx, a lost connection, a timeout or a
        response that is not completed fails the call, so it is tried again.
        A missing key, a 429 for an account out of credit, or another error
        status, such as a wrong key or model name, raises at once, since
        trying again cannot help. A response that is not a readable JSON
        object fails the call. Messages carry only the status and the
        error's type and code, never the body, so a server that echoes the
        request cannot leak the key.
        """
        empty = dict.fromkeys(USAGE_FIELDS, 0)
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        body = json.dumps(
            {
                "model": self.model,
                "input": prompt,
                "reasoning": {"effort": self.reasoning_effort},
                "store": False,
            }
        ).encode()
        request = urllib.request.Request(
            f"{self.api_base}/responses",
            data=body,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.call_timeout) as answer:
                response = json.loads(answer.read())
        except urllib.error.HTTPError as error:
            kind = error_kind(error.read())
            detail = f"HTTP {error.code} ({kind})"
            out_of_credit = kind.startswith("insufficient_quota")
            if (error.code in (408, 409, 429) and not out_of_credit) or (
                error.code >= 500
            ):
                return Reply(None, False, empty, detail)
            raise RuntimeError(f"the API refused the call, {detail}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            return Reply(None, False, empty, f"no response: {type(error).__name__}")
        except (UnicodeDecodeError, json.JSONDecodeError):
            return Reply(None, False, empty, "the response was not JSON")
        try:
            return read_response(response)
        except (AttributeError, TypeError, ValueError):
            return Reply(None, False, empty, "the response had an unknown shape")

    def _call_codex(self, prompt: str) -> Reply:
        """Run one call in an empty folder, with the prompt on its stdin."""
        with tempfile.TemporaryDirectory(prefix="astra-") as folder:
            try:
                done = subprocess.run(
                    self._command(),
                    input=prompt,
                    capture_output=True,
                    text=True,
                    cwd=folder,
                    timeout=self.call_timeout,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return Reply(
                    None, False, dict.fromkeys(USAGE_FIELDS, 0), "the call timed out"
                )
        reply = read_events(done.stdout)
        if done.returncode != 0 and reply.failed is None:
            reply.failed = f"codex exited with {done.returncode}: {done.stderr[-500:]}"
        return reply

    def _ask(self, prompt: str, n_rows: int) -> tuple[np.ndarray | None, Usage]:
        """Ask until a good reply, or the retries run out."""
        usage = Usage()
        for _ in range(self.n_retries + 1):
            # step: in_context.ask
            failures = 0
            while True:
                start = time.monotonic()
                reply = self._call_once(prompt)
                labels = None
                if reply.text is not None and not reply.used_tools:
                    labels = parse_labels(reply.text, n_rows)
                labeled = 0 if labels is None else int(np.sum(labels >= 0))
                print(
                    f"call: {time.monotonic() - start:.1f} s, "
                    f"{reply.usage['input_tokens']} in, "
                    f"{reply.usage['output_tokens']} out, "
                    f"{labeled}/{n_rows} labeled, tools {reply.used_tools}, "
                    f"failed {reply.failed is not None}",
                    file=sys.stderr,
                    flush=True,
                )
                if labels is None and reply.failed is None:
                    # A bad reply's opening, to tell a refusal from a format slip.
                    print(f"bad reply: {(reply.text or '')[:200]!r}", file=sys.stderr)
                usage.add("api_calls", 1)
                for name, value in reply.usage.items():
                    usage.add(name, value)
                if reply.failed is None:
                    break
                usage.add("failed_calls", 1)
                failures += 1
                if failures >= self.n_failures:
                    raise RuntimeError(
                        f"{self.backend} call failed {failures} times in a row: "
                        f"{reply.failed}"
                    )
                print(
                    f"{self.backend} call failed, retrying: {reply.failed}",
                    file=sys.stderr,
                )
                time.sleep(self.backoff * 2 ** (failures - 1))
            if labels is not None:
                return labels, usage
            usage.add("bad_replies", 1)
        return None, usage

    def _dollars(self, usage: Usage) -> float:
        totals, price = usage.totals, self.prices
        fresh = (
            totals["input_tokens"]
            - totals["cached_input_tokens"]
            - totals["cache_write_input_tokens"]
        )
        return (
            max(fresh, 0) * price["input"]
            + totals["cached_input_tokens"] * price["cached_input"]
            + totals["cache_write_input_tokens"] * price["cache_write"]
            + totals["output_tokens"] * price["output"]
        ) / 1e6

    def _labels(self, X: Any, t: Any) -> np.ndarray:
        """Each row's label index, 0 or 1, or -1 where it stays unlabeled."""
        inputs, steps = self._check(X, t)
        if steps.size == 0:
            return np.zeros(0, dtype=np.int64)
        # A new future starts wherever the step goes back.
        breaks = np.flatnonzero(np.diff(steps) < 0) + 1
        runs = np.split(np.arange(steps.size), breaks)
        # step: in_context.chunk
        if self.max_rows_per_call is not None:
            size = self.max_rows_per_call
            runs = [
                rows[start : start + size]
                for rows in runs
                for start in range(0, rows.size, size)
            ]
        # step: in_context.prompt
        window = getattr(self, "history_window", None)
        keep = slice(-window, None) if window else slice(None)
        prompts = [
            build_prompt(
                self.history_X.reshape(-1, inputs.shape[1])[keep],
                self.history_y[keep],
                self.history_t[keep],
                inputs[rows],
                steps[rows],
                hint=getattr(self, "prompt_hint", None),
            )
            for rows in runs
        ]
        out = np.full(steps.size, -1, dtype=np.int64)
        with concurrent.futures.ThreadPoolExecutor(self.max_concurrency) as pool:
            answers = list(
                pool.map(self._ask, prompts, [rows.size for rows in runs], timeout=None)
            )
        # step: in_context.predict
        for rows, (labels, usage) in zip(runs, answers, strict=True):
            usage.add("api_dollars", self._dollars(usage))
            if labels is None:
                usage.add("unlabeled_samples", rows.size)
            else:
                out[rows] = labels
                usage.add("unlabeled_samples", int(np.sum(labels < 0)))
            for name, value in usage.totals.items():
                self._usage.add(name, value)
        return out

    def predict(self, X: Any, t: Any) -> np.ndarray:
        """Return each row's label, or one outside the classes if unlabeled."""
        index = self._labels(X, t)
        outside = unlabeled_value(self.classes)
        dtype = np.result_type(self.classes, np.asarray(outside))
        labels = self.classes[np.clip(index, 0, 1)].astype(dtype)
        labels[index < 0] = outside
        return labels

    def predict_proba(self, X: Any, t: Any) -> np.ndarray:
        """Return 1 for the label given, and one half each where none is."""
        index = self._labels(X, t)
        p = np.where(index < 0, 0.5, index.astype(np.float64))
        return np.column_stack([1.0 - p, p])

    def usage(self) -> dict[str, float]:
        """Return the tokens, calls and dollars so far, summed over calls."""
        return dict(self._usage.totals)

    def state_bytes(self) -> int:
        """Return the size of the history, the only state the model holds."""
        return self.history_X.nbytes + self.history_y.nbytes + self.history_t.nbytes


def unlabeled_value(classes: np.ndarray) -> Any:
    """A label outside the classes, so an unlabeled row counts as an error.

    For integer classes, one less than the smallest, as a Python integer,
    so it cannot wrap around in the classes' type. For other numbers, NaN,
    which equals nothing. For strings, a string that is not among them.
    """
    if np.issubdtype(classes.dtype, np.integer) or classes.dtype == bool:
        return int(classes.min()) - 1
    if np.issubdtype(classes.dtype, np.number):
        return float("nan")
    value = "<unlabeled>"
    while value in set(classes.tolist()):
        value += "_"
    return value
