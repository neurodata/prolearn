"""Astra labels each future in context, through stand-ins for its backends.

No test calls the model. A fake ``codex`` script, and a fake Responses API
on a local port, read the prompt and answer as the test sets them to: with
the true labels of the flipping task's first block, with a command first,
with bad replies, or by failing.
"""

from __future__ import annotations

import http.server
import io
import json
import os
import re
import shutil
import stat
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import astra_model
import numpy as np
import pytest
from astra_model import (
    AstraModel,
    build_prompt,
    parse_labels,
    read_events,
    read_response,
)
from prolearn_worker import read_message, serve, write_message

from prolearn.benchmarks import AstraClassifier
from prolearn.resources import ResourceMeter

ROOT = Path(__file__).resolve().parents[1]

# The fake codex: it labels each query row 1 when x > 0, and acts as the
# file named by $FAKE_CODEX_MODE says, one mode per line, one line per call.
FAKE_CODEX = """\
import json, os, sys
prompt = sys.stdin.read()
log = os.environ["FAKE_CODEX_LOG"]
with open(log, "a") as out:
    out.write(json.dumps(prompt) + "\\n")
calls = sum(1 for _ in open(log))
modes = open(os.environ["FAKE_CODEX_MODE"]).read().split()
mode = modes[min(calls, len(modes)) - 1]
rows = prompt.strip().split("\\n")
start = len(rows) - 1 - rows[::-1].index("i,t,x")
labels = [f"{row.split(',')[0]},{int(float(row.split(',')[2]) > 0)}"
          for row in rows[start + 1 :]]
if mode == "skip":
    labels = labels[:-1]
usage = {"input_tokens": 100, "cached_input_tokens": 60,
         "cache_write_input_tokens": 0, "output_tokens": 10,
         "reasoning_output_tokens": 4}
def emit(event):
    print(json.dumps(event))
emit({"type": "thread.started", "thread_id": "x"})
if mode == "fail":
    emit({"type": "turn.failed", "error": {"message": "rate limited"}})
    sys.exit(1)
if mode == "tool":
    emit({"type": "item.completed",
          "item": {"id": "a", "type": "command_execution", "command": "ls"}})
text = ("\\n".join(labels) if mode in ("good", "tool", "skip")
        else "I cannot tell.")
emit({"type": "item.completed", "item": {"id": "b", "type": "agent_message",
                                         "text": text}})
emit({"type": "turn.completed", "usage": usage})
"""


@pytest.fixture
def codex(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Write the fake codex, and return a function that sets its modes."""
    script = tmp_path / "codex"
    script.write_text(f"#!{sys.executable}\n{FAKE_CODEX}")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    log = tmp_path / "calls.jsonl"
    modes = tmp_path / "modes"
    monkeypatch.setenv("FAKE_CODEX_LOG", str(log))
    monkeypatch.setenv("FAKE_CODEX_MODE", str(modes))

    def set_modes(*names: str) -> tuple[str, Path]:
        modes.write_text("\n".join(names))
        log.write_text("")
        return str(script), log

    return set_modes


def history() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Three samples of the first block, where y is 1 when x > 0."""
    X = np.array([[1.5], [-1.2345678], [1.8]])
    return X, (X[:, 0] > 0).astype(int), np.array([1, 2, 3])


def test_prompt_holds_the_rows_to_4_significant_figures() -> None:
    """The history's rows are t,x,y, then the queries' rows are t,x."""
    X, y, t = history()
    prompt = build_prompt(X, y, t, np.array([[210.54321]]), np.array([4]))
    lines = prompt.splitlines()
    assert lines[2:6] == ["t,x,y", "1,1.5,1", "2,-1.235,0", "3,1.8,1"]
    assert lines[-2:] == ["i,t,x", "1,4,210.5"]
    assert "1 rows below" in prompt
    assert "i,y" in prompt
    assert "change" not in prompt


def test_prompt_without_history_says_so() -> None:
    """At step 0 the prompt holds only the queries."""
    empty = np.zeros((0, 2))
    prompt = build_prompt(
        empty, np.zeros(0), np.zeros(0), np.ones((1, 2)), np.array([1])
    )
    assert "No samples have been seen yet." in prompt
    assert prompt.splitlines()[-2:] == ["i,t,x1,x2", "1,1,1,1"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1,1\n2,0\n3,1", [1, 0, 1]),
        ("Labels:\n 3 , 1 \n\n1,1\n2,0\n", [1, 0, 1]),
        ("1,1\n2,0", [1, 0, -1]),
        ("1,1\n2,2\n3,0\n4,1", [1, -1, 0]),
        ("1,1\n1,0\n2,0\n2,0", [-1, 0, -1]),
        ("1\n0\n1", None),
        ("I cannot tell.", None),
        ("0,1\n9,0", None),
    ],
)
def test_parse_labels(text: str, expected: list[int] | None) -> None:
    """Labels match rows by number. A skipped, conflicting or unnumbered row
    stays unlabeled, and a reply with no usable line is bad."""
    labels = parse_labels(text, 3)
    if expected is None:
        assert labels is None
    else:
        np.testing.assert_array_equal(labels, expected)


def test_read_events_finds_tools_usage_and_failures() -> None:
    """Any item but the answer and reasoning is tool use."""
    good = "\n".join(
        json.dumps(e)
        for e in (
            {"type": "item.completed", "item": {"type": "reasoning", "text": ""}},
            {"type": "item.completed", "item": {"type": "agent_message", "text": "1"}},
            {"type": "turn.completed", "usage": {"input_tokens": 5}},
        )
    )
    reply = read_events("noise\n" + good)
    assert (reply.text, reply.used_tools, reply.failed) == ("1", False, None)
    assert reply.usage["input_tokens"] == 5
    tool = json.dumps({"type": "item.started", "item": {"type": "web_search"}})
    assert read_events(tool + "\n" + good).used_tools
    assert str(read_events("").failed).startswith("the turn never completed")
    failed = read_events(json.dumps({"type": "turn.failed"}))
    assert failed.failed is not None
    # A reconnect is an error event, but a turn that then completes is good.
    reconnect = json.dumps({"type": "error", "message": "Reconnecting... 429"})
    assert read_events(reconnect + "\n" + good).failed is None
    assert "Reconnecting" in str(read_events(reconnect).failed)


def model(codex_path: str, **params: Any) -> AstraModel:
    """An Astra model on the fake codex, fit to the history, with no waits."""
    astra = AstraModel(backend="codex", codex=codex_path, backoff=0.0, **params)
    astra.fit(*history()[:2], history()[2])
    return astra


def futures() -> tuple[np.ndarray, np.ndarray]:
    """Two futures of steps 4 to 6: the step goes back between them."""
    X = np.array([[1.1], [-1.7], [1.3], [-1.9], [-1.1], [1.6]])
    return X, np.array([4, 5, 6, 4, 5, 6])


def test_each_future_is_its_own_call(codex: Any) -> None:
    """Two futures make two calls, each with its own rows, and count usage."""
    path, log = codex("good")
    astra = model(path, max_concurrency=1)
    X, t = futures()
    np.testing.assert_array_equal(astra.predict(X, t), (X[:, 0] > 0).astype(int))
    prompts = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(prompts) == 2
    assert prompts[0].endswith("i,t,x\n1,4,1.1\n2,5,-1.7\n3,6,1.3\n")
    assert prompts[1].endswith("i,t,x\n1,4,-1.9\n2,5,-1.1\n3,6,1.6\n")
    usage = astra.usage()
    assert usage["api_calls"] == 2
    assert usage["input_tokens"] == 200
    assert usage["bad_replies"] == usage["unlabeled_samples"] == 0
    # (40 fresh x 8 + 60 cached x 0.4 + 10 out x 40) per call, per million.
    assert usage["api_dollars"] == pytest.approx(2 * (320 + 24 + 400) / 1e6)


def test_a_reply_that_ran_a_command_is_asked_again(codex: Any) -> None:
    """Tool use makes a reply bad, even with good labels."""
    path, _ = codex("tool", "good")
    astra = model(path)
    X, t = futures()
    np.testing.assert_array_equal(
        astra.predict(X[:3], t[:3]), (X[:3, 0] > 0).astype(int)
    )
    assert astra.usage()["api_calls"] == 2
    assert astra.usage()["bad_replies"] == 1


def test_a_skipped_row_is_unlabeled_and_the_rest_kept(codex: Any) -> None:
    """A reply that skips a row is not bad: only that row counts as an error."""
    path, _ = codex("skip")
    astra = model(path)
    X, t = futures()
    labels = astra.predict(X[:3], t[:3])
    np.testing.assert_array_equal(labels[:2], (X[:2, 0] > 0).astype(int))
    assert labels[2] == -1
    assert astra.usage()["api_calls"] == 1
    assert astra.usage()["bad_replies"] == 0
    assert astra.usage()["unlabeled_samples"] == 1


@pytest.mark.slow
def test_rows_left_unlabeled_count_as_errors(codex: Any) -> None:
    """After the retries, a row gets a label outside the classes."""
    path, _ = codex("bad")
    astra = model(path, n_retries=2)
    X, t = futures()
    labels = astra.predict(X[:3], t[:3])
    np.testing.assert_array_equal(labels, [-1, -1, -1])
    assert astra.usage()["api_calls"] == 3
    assert astra.usage()["bad_replies"] == 3
    assert astra.usage()["unlabeled_samples"] == 3
    proba = astra.predict_proba(X[:3], t[:3])
    np.testing.assert_array_equal(proba, np.full((3, 2), 0.5))


def test_unlabeled_rows_are_errors_with_unsigned_classes(codex: Any) -> None:
    """The unlabeled value does not wrap into a class of an unsigned type."""
    path, _ = codex("bad")
    astra = AstraModel(backend="codex", codex=path, backoff=0.0, n_retries=0)
    X, y, t = history()
    astra.fit(X, np.where(y == 1, 255, 0).astype(np.uint8), t)
    labels = astra.predict(*futures())
    assert not np.isin(labels, [0, 255]).any()


def test_a_failed_call_is_tried_again_then_raises(codex: Any) -> None:
    """Failures are not replies: they wait, retry, and in the end raise."""
    path, _ = codex("fail", "good")
    astra = model(path)
    X, t = futures()
    astra.predict(X[:3], t[:3])
    assert astra.usage()["failed_calls"] == 1
    assert astra.usage()["bad_replies"] == 0
    path, log = codex("fail")
    with pytest.raises(RuntimeError, match="failed 2 times"):
        model(path, n_failures=2).predict(X[:3], t[:3])
    assert len(log.read_text().splitlines()) == 2


def test_history_grows_and_keeps_several_samples_per_step() -> None:
    """partial_fit adds rows, and a step may hold several."""
    astra = AstraModel()
    astra.partial_fit(np.ones((2, 1)), [0, 1], [1, 1], classes=[0, 1])
    astra.partial_fit(np.ones((1, 1)), [1], [2])
    np.testing.assert_array_equal(astra.history_t, [1, 1, 2])
    assert astra.state_bytes() == 3 * 8 * 3
    with pytest.raises(ValueError, match="must not decrease"):
        astra.partial_fit(np.ones((1, 1)), [1], [1])
    with pytest.raises(ValueError, match="exactly two classes"):
        astra.fit(np.ones((3, 1)), [0, 1, 2], [1, 2, 3])


def test_unlabeled_value_lies_outside_the_classes() -> None:
    """Integers get one below the least, without wrapping, floats NaN, and
    strings a new string."""
    assert astra_model.unlabeled_value(np.array([3, 7])) == 2
    assert astra_model.unlabeled_value(np.array([0, 255], dtype=np.uint8)) == -1
    assert np.isnan(astra_model.unlabeled_value(np.array([0.0, 1.0])))
    value = astra_model.unlabeled_value(np.array(["<unlabeled>", "b"]))
    assert value not in ("<unlabeled>", "b")


def test_the_protocol_carries_usage() -> None:
    """A model's usage rides on every reply."""

    class Counting:
        def predict(self, X: Any, t: Any) -> Any:
            return np.zeros(len(X), dtype=int)

        def usage(self) -> dict[str, float]:
            return {"input_tokens": 7}

    inbox = io.BytesIO()
    write_message(inbox, "predict", {"X": np.zeros((2, 1)), "t": np.ones(2)})
    write_message(inbox, "close", {})
    inbox.seek(0)
    outbox = io.BytesIO()
    serve(Counting(), inbox, outbox)
    outbox.seek(0)
    header, _ = read_message(outbox)
    assert header["usage"] == {"input_tokens": 7.0}


def test_the_meter_records_each_checkpoints_growth() -> None:
    """Usage readings are growth since the last snapshot, and dollars estimated."""

    class Hosted:
        def __init__(self) -> None:
            self.usage_: dict[str, float] = {}
            self.state_bytes_ = 0

    learner = Hosted()
    with ResourceMeter() as meter:
        assert "input_tokens" not in meter.snapshot(learner)
        learner.usage_ = {"input_tokens": 10.0, "api_dollars": 0.5}
        first = meter.snapshot(learner)
        learner.usage_ = {"input_tokens": 25.0, "api_dollars": 0.75}
        second = meter.snapshot(learner)
        # A restarted worker counts from 0 again.
        learner.usage_ = {"input_tokens": 4.0, "api_dollars": 0.25}
        third = meter.snapshot(learner)
    assert first["input_tokens"] == {"value": 10.0, "status": "measured"}
    assert second["input_tokens"]["value"] == 15.0
    assert second["api_dollars"] == {"value": 0.25, "status": "estimated"}
    assert third["input_tokens"]["value"] == 4.0


@pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv")
@pytest.mark.slow
def test_the_classifier_runs_the_worker(codex: Any, tmp_path: Path) -> None:
    """Through the worker: labels, usage, and an unlabeled row as an error."""
    path, _ = codex("good")
    X, y, t = history()
    with AstraClassifier(
        backend="codex", codex=path, backoff=0.0, log_file=tmp_path / "log"
    ) as clf:
        clf.fit(X, y, t=t)
        Xf, tf = futures()
        np.testing.assert_array_equal(clf.predict(Xf, t=tf), (Xf[:, 0] > 0).astype(int))
        assert clf.usage_["api_calls"] == 2
        assert clf.flops_ is None
        codex("bad")
        assert list(clf.predict(Xf[:3], t=tf[:3])) == [-1, -1, -1]
        assert clf.usage_["unlabeled_samples"] == 3


def test_worker_environment_is_locked() -> None:
    """The worker's lock file is committed beside its project."""
    folder = ROOT / "benchmarks" / "astra"
    assert (folder / "uv.lock").is_file()
    assert os.access(folder / "worker.py", os.R_OK)


class FakeAPI(http.server.BaseHTTPRequestHandler):
    """A stand-in for ``POST /responses``, which acts as its server's modes say.

    ``good`` labels each query row 1 when x > 0. ``slow`` answers 429,
    ``down`` answers 500, ``denied`` answers 401 and ``broke`` answers 429
    for an account out of credit. ``echo`` answers 500 with the request's
    headers in its body. ``garbage`` and ``list`` answer 200 with text that
    is not JSON and with a JSON list. ``cut`` answers with an
    incomplete response.
    """

    def do_POST(self) -> None:
        """Answer one request with the next mode."""
        server: Any = self.server
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        server.requests.append((self.path, dict(self.headers), body))
        mode = server.modes.pop(0) if len(server.modes) > 1 else server.modes[0]
        if mode in ("echo", "garbage", "list"):
            status = 500 if mode == "echo" else 200
            text = {
                "echo": json.dumps({"error": {"type": str(self.headers)}}),
                "garbage": "<html>bad gateway",
                "list": "[1, 2]",
            }[mode]
            self.send_response(status)
            self.end_headers()
            self.wfile.write(text.encode())
            return
        if mode in ("slow", "down", "denied", "broke"):
            codes = {"slow": 429, "down": 500, "denied": 401, "broke": 429}
            self.send_response(codes[mode])
            self.end_headers()
            kind = "insufficient_quota" if mode == "broke" else "rate_limit"
            self.wfile.write(json.dumps({"error": {"type": kind}}).encode())
            return
        rows = re.findall(r"^(\d+),\d+,(\S+)$", body["input"], re.MULTILINE)
        text = "\n".join(f"{i},{int(float(x) > 0)}" for i, x in rows)
        response = {
            "status": "incomplete" if mode == "cut" else "completed",
            "output": [
                {"type": "reasoning"},
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": text}],
                },
            ],
            "usage": {
                "input_tokens": 100,
                "input_tokens_details": {"cached_tokens": 60},
                "output_tokens": 10,
                "output_tokens_details": {"reasoning_tokens": 4},
            },
        }
        data = json.dumps(response).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: Any) -> None:
        """Keep the test output quiet."""


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """Serve the fake API on a free local port, with a test key."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    server: Any = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeAPI)
    requests: list[Any] = []
    server.requests = requests
    server.modes = ["good"]
    server.base = f"http://127.0.0.1:{server.server_address[1]}/v1"
    # A short poll lets shutdown return at once, not after the default 0.5 s.
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def api_model(api: Any, **params: Any) -> AstraModel:
    """An Astra model on the fake API, fit to the history, with no waits."""
    astra = AstraModel(api_base=api.base, backoff=0.0, **params)
    astra.fit(*history()[:2], history()[2])
    return astra


@pytest.mark.slow
def test_the_api_backend_labels_each_future(api: Any) -> None:
    """Each future is one request, with the model, effort, key and no storage."""
    astra = api_model(api, max_concurrency=1)
    X, t = futures()
    np.testing.assert_array_equal(astra.predict(X, t), (X[:, 0] > 0).astype(int))
    assert len(api.requests) == 2
    path, headers, body = api.requests[0]
    assert path == "/v1/responses"
    assert headers["Authorization"] == "Bearer test-key"
    assert body["model"] == "gpt-6.2-astra"
    assert body["reasoning"] == {"effort": "low"}
    assert body["store"] is False
    assert "tools" not in body
    assert body["input"].endswith("i,t,x\n1,4,1.1\n2,5,-1.7\n3,6,1.3\n")
    usage = astra.usage()
    assert usage["input_tokens"] == 200
    assert usage["cached_input_tokens"] == 120
    assert usage["reasoning_output_tokens"] == 8
    assert usage["api_dollars"] == pytest.approx(2 * (320 + 24 + 400) / 1e6)


@pytest.mark.parametrize("mode", ["slow", "down", "cut", "garbage", "list"])
@pytest.mark.slow
def test_the_api_tries_a_failed_call_again(api: Any, mode: str) -> None:
    """A rate limit, a server error or a cut-off response is not a reply."""
    api.modes = [mode, "good"]
    astra = api_model(api)
    X, t = futures()
    np.testing.assert_array_equal(
        astra.predict(X[:3], t[:3]), (X[:3, 0] > 0).astype(int)
    )
    assert astra.usage()["failed_calls"] == 1
    assert astra.usage()["bad_replies"] == 0


@pytest.mark.slow
def test_the_api_raises_after_failures_in_a_row(api: Any) -> None:
    """Failures in a row raise, so the run stops and can resume."""
    api.modes = ["down"]
    astra = api_model(api, n_failures=2)
    X, t = futures()
    with pytest.raises(RuntimeError, match="HTTP 500"):
        astra.predict(X[:3], t[:3])
    assert len(api.requests) == 2


@pytest.mark.slow
def test_the_api_needs_a_key(api: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a key no request is sent, and the message names the variable."""
    monkeypatch.delenv("OPENAI_API_KEY")
    astra = api_model(api)
    X, t = futures()
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY is not set"):
        astra.predict(X[:3], t[:3])
    assert api.requests == []


@pytest.mark.parametrize(("mode", "code"), [("denied", 401), ("broke", 429)])
@pytest.mark.slow
def test_a_refused_call_raises_at_once(api: Any, mode: str, code: int) -> None:
    """A wrong key, a wrong model name or no credit is not tried again."""
    api.modes = [mode]
    astra = api_model(api)
    X, t = futures()
    with pytest.raises(RuntimeError, match=f"HTTP {code}"):
        astra.predict(X[:3], t[:3])
    assert len(api.requests) == 1


@pytest.mark.slow
def test_an_error_body_never_reaches_a_message(
    api: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    """A body that echoes the key stays out of the log and the exception."""
    api.modes = ["echo"]
    astra = api_model(api, n_failures=2)
    X, t = futures()
    with pytest.raises(RuntimeError) as raised:
        astra.predict(X[:3], t[:3])
    assert "test-key" not in str(raised.value)
    assert "test-key" not in capsys.readouterr().err
    assert "HTTP 500" in str(raised.value)


def test_read_response_marks_tool_use() -> None:
    """An output item other than a message or reasoning is tool use."""
    reply = read_response(
        {
            "status": "completed",
            "output": [{"type": "web_search_call"}],
            "usage": {"input_tokens": 5, "output_tokens": 1},
        }
    )
    assert reply.used_tools
    assert reply.text is None
    assert reply.usage["input_tokens"] == 5
    assert reply.failed is None


def test_an_unknown_backend_is_refused() -> None:
    """Only the API and codex are backends."""
    with pytest.raises(ValueError, match="backend"):
        AstraModel(backend="carrier pigeon")
