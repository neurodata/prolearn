"""Qwen labels each future in context, through a stand-in for vLLM.

No test runs the model. A fake chat endpoint on a local port reads each
prompt and answers as the test sets it to: with the true labels, cut off,
with a tool call, or with an error status. A fake ``vllm`` command serves
the same endpoint, to test how the model starts and stops its server.
"""

from __future__ import annotations

import http.server
import io
import json
import os
import re
import stat
import subprocess
import sys
import threading
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
import qwen_model
from astra_model import build_prompt
from hypothesis import given, settings
from hypothesis import strategies as st
from prolearn_worker import read_message, serve, write_message
from qwen_model import QwenModel, count_rows, read_chat

from prolearn.benchmarks import QwenClassifier
from prolearn.resources import ResourceMeter

ROOT = Path(__file__).resolve().parents[1]


def history() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Three samples, labeled 1 when x > 0."""
    X = np.array([[0.5], [-1.25], [2.0]])
    return X, (X[:, 0] > 0).astype(int), np.array([1, 2, 3])


def futures() -> tuple[np.ndarray, np.ndarray]:
    """Two futures of three rows each, split where the step goes back."""
    X = np.array([[1.1], [-1.7], [1.3], [-0.2], [0.9], [-3.0]])
    return X, np.array([4, 5, 6, 4, 5, 6])


def chat(text: str | None, finish: str = "stop", tools: bool = False) -> bytes:
    """A chat completion that answers ``text``."""
    message: dict[str, Any] = {
        "role": "assistant",
        "content": text,
        "reasoning": "thinking",
    }
    if tools:
        message["tool_calls"] = [{"id": "a", "type": "function"}]
    return json.dumps(
        {
            "choices": [{"message": message, "finish_reason": finish}],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 30,
                "prompt_tokens_details": {"cached_tokens": 40},
                "completion_tokens_details": {"reasoning_tokens": 20},
            },
        }
    ).encode()


class FakeVLLM(http.server.BaseHTTPRequestHandler):
    """A stand-in for vLLM's ``/health`` and ``/v1/chat/completions``.

    ``good`` labels each query row 1 when x > 0. ``cut`` answers with no
    content, cut off in its thinking. ``tool`` answers with a tool call.
    ``down`` answers 500 and ``long`` answers 400.
    """

    def do_GET(self) -> None:
        """Say the server is healthy."""
        self.send_response(200)
        self.end_headers()

    def do_POST(self) -> None:
        """Answer one request with the next mode."""
        server: Any = self.server
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        server.requests.append((self.path, body))
        mode = server.modes.pop(0) if len(server.modes) > 1 else server.modes[0]
        if mode in ("down", "long"):
            self.send_response(500 if mode == "down" else 400)
            self.end_headers()
            self.wfile.write(b'{"error": "no"}')
            return
        prompt = body["messages"][0]["content"]
        queries = prompt.split("i,t,x\n")[-1]
        rows = re.findall(r"^(\d+),\d+,(\S+)$", queries, re.MULTILINE)
        text = "\n".join(f"{i},{int(float(x) > 0)}" for i, x in rows)
        data = {
            "good": chat(text),
            "cut": chat(None, finish="length"),
            "tool": chat(text, tools=True),
        }[mode]
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: Any) -> None:
        """Keep the test output quiet."""


@pytest.fixture
def vllm() -> Iterator[Any]:
    """Serve the fake vLLM on a free local port."""
    server: Any = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeVLLM)
    requests: list[Any] = []
    server.requests = requests
    server.modes = ["good"]
    server.base = f"http://127.0.0.1:{server.server_address[1]}/v1"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def fitted(vllm: Any, **params: Any) -> QwenModel:
    """A Qwen model on the fake server, fit to the history, with no waits."""
    qwen = QwenModel(api_base=vllm.base, backoff=0.0, **params)
    X, y, t = history()
    qwen.fit(X, y, t)
    return qwen


def test_count_rows_reads_the_query_rows() -> None:
    """The rows to label are those after the i,t,x header."""
    X, y, t = history()
    prompt = build_prompt(X, y, t, X[:2], t[:2])
    assert count_rows(prompt) == 2
    assert count_rows(build_prompt(X[:0], y[:0], t[:0], X, t)) == 3


def test_the_request_thinks_within_its_budget() -> None:
    """Thinking is on and capped, the reply has room for each row, and no
    tools or seed are sent."""
    qwen = QwenModel(thinking_budget=100)
    X, y, t = history()
    body = qwen.request(build_prompt(X, y, t, X, t))
    assert body["model"] == "Qwen/Qwen3.5-0.8B"
    assert body["thinking_token_budget"] == 100
    assert body["chat_template_kwargs"] == {"enable_thinking": True}
    assert body["max_tokens"] == 100 + qwen_model.ANSWER_MARGIN + 3 * 8
    assert (body["temperature"], body["top_p"], body["top_k"]) == (0.6, 0.95, 20)
    assert body["presence_penalty"] == 1.5


def test_a_zero_budget_turns_thinking_off() -> None:
    """With no budget the template skips thinking and the reply holds only
    the rows."""
    X, y, t = history()
    body = QwenModel(thinking_budget=0).request(build_prompt(X, y, t, X, t))
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "thinking_token_budget" not in body
    assert body["max_tokens"] == qwen_model.ANSWER_MARGIN + 3 * 8
    assert "tools" not in body
    assert "seed" not in body


def test_read_chat_reads_the_answer_tools_and_usage() -> None:
    """The content is the answer, a tool call marks it, and the usage maps
    to Astra's fields. A response with no choices raises."""
    reply = read_chat(json.loads(chat("1,0")))
    assert reply.text == "1,0"
    assert reply.used_tools is False
    assert reply.failed is None
    assert reply.usage["input_tokens"] == 100
    assert reply.usage["cached_input_tokens"] == 40
    assert reply.usage["output_tokens"] == 30
    assert reply.usage["reasoning_output_tokens"] == 20
    assert read_chat(json.loads(chat("1,0", tools=True))).used_tools is True
    assert read_chat(json.loads(chat(None, finish="length"))).text is None
    with pytest.raises(ValueError, match="no choices"):
        read_chat({"choices": []})


@pytest.mark.slow
def test_each_future_is_one_chat_call(vllm: Any) -> None:
    """Each future is one request to the chat endpoint, labeled from its reply,
    with tokens, FLOPs and GPU-seconds counted, and nothing priced."""
    qwen = fitted(vllm, max_concurrency=1)
    X, t = futures()
    np.testing.assert_array_equal(qwen.predict(X, t), (X[:, 0] > 0).astype(int))
    assert [path for path, _ in vllm.requests] == ["/v1/chat/completions"] * 2
    prompt = vllm.requests[0][1]["messages"][0]["content"]
    assert prompt.endswith("i,t,x\n1,4,1.1\n2,5,-1.7\n3,6,1.3\n")
    usage = qwen.usage()
    assert usage["api_calls"] == 2
    assert usage["input_tokens"] == 200
    assert usage["output_tokens"] == 60
    assert usage["gpu_seconds"] > 0
    assert "api_dollars" not in usage
    assert qwen.count_flops("predict") == 2.0 * qwen_model.LANGUAGE_PARAMETERS * 260
    assert qwen.count_flops("predict") == 0.0
    assert qwen.count_flops("fit") == 0.0


@pytest.mark.slow
@pytest.mark.parametrize("mode", ["cut", "tool"])
def test_a_bad_reply_is_asked_again(vllm: Any, mode: str) -> None:
    """A reply cut off before its answer, or with a tool call, is bad, and
    asked again with the same prompt."""
    vllm.modes = [mode, "good"]
    qwen = fitted(vllm)
    X, t = futures()
    np.testing.assert_array_equal(
        qwen.predict(X[:3], t[:3]), (X[:3, 0] > 0).astype(int)
    )
    assert len(vllm.requests) == 2
    assert qwen.usage()["bad_replies"] == 1


@pytest.mark.slow
def test_a_failed_call_is_tried_again_then_raises(vllm: Any) -> None:
    """A server error is not a reply: it is tried again, and after n_failures
    in a row it raises."""
    vllm.modes = ["down", "good"]
    qwen = fitted(vllm)
    X, t = futures()
    qwen.predict(X[:3], t[:3])
    assert qwen.usage()["failed_calls"] == 1
    vllm.modes = ["down"]
    with pytest.raises(RuntimeError, match="failed 5 times in a row"):
        qwen.predict(X[:3], t[:3])


@pytest.mark.slow
def test_a_refused_request_raises_at_once(vllm: Any) -> None:
    """A 400, such as a prompt longer than the context, is not tried again."""
    vllm.modes = ["long"]
    qwen = fitted(vllm)
    X, t = futures()
    with pytest.raises(RuntimeError, match="vllm refused the call, HTTP 400"):
        qwen.predict(X[:3], t[:3])
    assert len(vllm.requests) == 1


# The fake vllm command: it serves the fake endpoint on the port it is given,
# after writing its arguments to the file $FAKE_VLLM_ARGS names. In mode
# "die" it exits at once.
FAKE_SERVE = """\
import http.server, json, os, sys
sys.path[:0] = {paths!r}
from test_qwen import FakeVLLM
args = sys.argv[1:]
with open(os.environ["FAKE_VLLM_ARGS"], "w") as out:
    json.dump({{"args": args, "tmpdir": os.environ.get("TMPDIR")}}, out)
if os.environ.get("FAKE_VLLM_MODE") == "die":
    sys.exit(3)
server = http.server.HTTPServer(
    ("127.0.0.1", int(args[args.index("--port") + 1])), FakeVLLM
)
server.requests = []
server.modes = ["good"]
server.serve_forever()
"""


@pytest.fixture
def fake_vllm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A ``vllm`` command that runs the fake server."""
    script = tmp_path / "fake_vllm.py"
    paths = [
        str(ROOT / folder)
        for folder in (
            "tests",
            "benchmarks/worker",
            "benchmarks/astra",
            "benchmarks/qwen",
        )
    ]
    script.write_text(FAKE_SERVE.format(paths=paths))
    command = tmp_path / "vllm"
    command.write_text(f'#!/bin/sh\nexec {sys.executable} {script} "$@"\n')
    command.chmod(command.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("FAKE_VLLM_ARGS", str(tmp_path / "args.json"))
    return command


@pytest.mark.slow
@pytest.mark.skipif(os.name != "posix", reason="needs a POSIX shell")
def test_the_model_starts_and_stops_its_server(fake_vllm: Path) -> None:
    """The first call starts vllm serve, text only with Qwen3's reasoning
    parser and the seed, waits until it is healthy, and close stops it."""
    qwen = QwenModel(vllm=str(fake_vllm), seed=7, backoff=0.0, max_model_len=4096)
    X, y, t = history()
    qwen.fit(X, y, t)
    Xf, tf = futures()
    np.testing.assert_array_equal(qwen.predict(Xf, tf), (Xf[:, 0] > 0).astype(int))
    seen = json.loads(Path(os.environ["FAKE_VLLM_ARGS"]).read_text())
    args = seen["args"]
    # Its own temporary folder, so another account's download lock in the
    # shared one cannot stop it.
    assert Path(seen["tmpdir"]).name.startswith("qwen-vllm-")
    assert Path(seen["tmpdir"]).is_dir()
    assert args[:2] == ["serve", "Qwen/Qwen3.5-0.8B"]
    assert args[args.index("--reasoning-parser") + 1] == "qwen3"
    assert args[args.index("--seed") + 1] == "7"
    assert args[args.index("--max-model-len") + 1] == "4096"
    assert "--language-model-only" in args
    server = qwen.server
    assert server is not None
    qwen.close()
    assert server.poll() is not None


@pytest.mark.slow
@pytest.mark.skipif(os.name != "posix", reason="needs a POSIX shell")
def test_a_server_that_dies_while_starting_raises(
    fake_vllm: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A server that exits before it is healthy raises, with its exit code."""
    monkeypatch.setenv("FAKE_VLLM_MODE", "die")
    qwen = QwenModel(vllm=str(fake_vllm), backoff=0.0)
    X, y, t = history()
    qwen.fit(X, y, t)
    with pytest.raises(RuntimeError, match="exited with 3 while starting"):
        qwen.predict(X[:1], t[:1])


def test_the_classifier_names_its_worker() -> None:
    """The classifier runs benchmarks/qwen/ with its own settings."""
    clf = QwenClassifier(seed=3, thinking_budget=512)
    assert clf.worker_name == "qwen"
    params = clf._worker_params()
    assert params["seed"] == 3
    assert params["thinking_budget"] == 512
    assert set(params) <= set(
        QwenModel.__init__.__code__.co_varnames[
            1 : QwenModel.__init__.__code__.co_argcount
        ]
    )


def test_worker_environment_is_locked_to_linux() -> None:
    """The lock file is committed, and pins vLLM for Linux only."""
    folder = ROOT / "benchmarks" / "qwen"
    assert (folder / "uv.lock").is_file()
    assert os.access(folder / "worker.py", os.R_OK)
    text = (folder / "pyproject.toml").read_text()
    assert '"vllm==0.34.0"' in text
    assert "environments = [\"sys_platform == 'linux'\"]" in text


@pytest.mark.slow
def test_the_worker_imports_astra_model() -> None:
    """The worker script finds astra_model in Astra's folder, as on the cluster,
    with only the worker package on the path."""
    worker = ROOT / "benchmarks" / "qwen" / "worker.py"
    code = (
        "import runpy, sys; "
        f"names = runpy.run_path({str(worker)!r}, run_name='check'); "
        "sys.stderr.write(names['QwenModel'].__name__)"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONPATH": str(ROOT / "benchmarks" / "worker")},
        cwd=ROOT / "benchmarks" / "qwen",
    )
    assert done.stderr.endswith("QwenModel")


class FakeProcess:
    """A psutil process with a fixed RSS and children."""

    rss: ClassVar[dict[int, int]] = {10: 100, 11: 200, 12: 300}

    def __init__(self, pid: int) -> None:
        self.pid = pid

    def children(self, recursive: bool = False) -> list[FakeProcess]:
        """The server's engine processes."""
        return [FakeProcess(11), FakeProcess(12)] if self.pid == 10 else []

    def memory_info(self) -> Any:
        """Its RSS."""
        return types.SimpleNamespace(rss=self.rss[self.pid])


def fake_nvml(held: dict[int, int]) -> types.ModuleType:
    """An NVML with one GPU whose processes hold ``held`` bytes each."""
    nvml = types.ModuleType("pynvml")
    nvml.NVMLError = RuntimeError  # type: ignore[attr-defined]
    nvml.nvmlInit = lambda: None  # type: ignore[attr-defined]
    nvml.nvmlShutdown = lambda: None  # type: ignore[attr-defined]
    nvml.nvmlDeviceGetCount = lambda: 1  # type: ignore[attr-defined]
    nvml.nvmlDeviceGetHandleByIndex = lambda index: index  # type: ignore[attr-defined]
    nvml.nvmlDeviceGetComputeRunningProcesses = lambda device: [  # type: ignore[attr-defined]
        types.SimpleNamespace(pid=pid, usedGpuMemory=used) for pid, used in held.items()
    ]
    return nvml


def test_peak_memory_reads_the_server_and_its_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The server's RSS is summed over its process tree, its GPU memory over
    the processes NVML lists of that tree, and each keeps its largest value."""
    psutil = types.ModuleType("psutil")
    psutil.Process = FakeProcess  # type: ignore[attr-defined]
    psutil.Error = RuntimeError  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "psutil", psutil)
    monkeypatch.setitem(sys.modules, "pynvml", fake_nvml({12: 5000, 99: 7}))
    qwen = QwenModel()
    assert qwen.peak_memory() == (None, None)
    qwen.server = types.SimpleNamespace(pid=10)  # type: ignore[assignment]
    assert qwen.peak_memory() == (600, 5000)
    monkeypatch.setitem(sys.modules, "pynvml", fake_nvml({99: 7}))
    monkeypatch.setattr(FakeProcess, "rss", {10: 50, 11: 50, 12: 50})
    assert qwen.peak_memory() == (600, 5000)
    assert qwen_model.tree_memory(10) == (150, None)


def test_without_psutil_the_memory_is_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without psutil or NVML, nothing is read, and nothing raises."""
    monkeypatch.setitem(sys.modules, "psutil", None)
    monkeypatch.setitem(sys.modules, "pynvml", None)
    assert qwen_model.tree_memory(os.getpid()) == (None, None)
    assert qwen_model.gpu_memory({os.getpid()}) is None


def test_the_protocol_adds_a_servers_memory() -> None:
    """A model's peak_memory adds its server's RSS to the worker's own, and
    sends its device peak, which the classifier keeps and the meter records."""

    class Served:
        def predict(self, X: Any, t: Any) -> Any:
            return np.zeros(len(X), dtype=int)

        def peak_memory(self) -> tuple[int | None, int | None]:
            return 10**12, 3 * 10**9

    inbox = io.BytesIO()
    write_message(inbox, "predict", {"X": np.zeros((2, 1)), "t": np.ones(2)})
    write_message(inbox, "close", {})
    inbox.seek(0)
    outbox = io.BytesIO()
    serve(Served(), inbox, outbox)
    outbox.seek(0)
    header, _ = read_message(outbox)
    assert header["peak_rss_bytes"] > 10**12
    assert header["device_peak_bytes"] == 3 * 10**9
    clf = QwenClassifier()
    clf._keep(header)
    clf._keep({"device_peak_bytes": 10**9})
    assert clf.worker_device_peak_memory_bytes_ == 3 * 10**9
    with ResourceMeter() as meter:
        reading = meter.snapshot(clf)["device_peak_memory_bytes"]
    assert reading == {"value": 3 * 10**9, "status": "measured"}


def test_a_fit_reports_the_models_size() -> None:
    """A training call reports the language model's weights and their bytes
    in bf16, and an unknown weight type reports none."""
    inbox = io.BytesIO()
    write_message(
        inbox, "fit", {"X": np.zeros((2, 1)), "y": np.arange(2), "t": np.ones(2)}
    )
    write_message(inbox, "close", {})
    inbox.seek(0)
    outbox = io.BytesIO()
    serve(QwenModel(), inbox, outbox)
    outbox.seek(0)
    header, _ = read_message(outbox)
    assert header["parameters"] == qwen_model.LANGUAGE_PARAMETERS
    assert header["model_bytes"] == 2 * qwen_model.LANGUAGE_PARAMETERS
    assert QwenModel(dtype="float32").model_size() == (
        qwen_model.LANGUAGE_PARAMETERS,
        4 * qwen_model.LANGUAGE_PARAMETERS,
    )
    assert QwenModel(dtype="auto").model_size() is None


# Property tests, one per step this module implements or passes through.

rows = st.integers(min_value=0, max_value=12)
features = st.integers(min_value=1, max_value=3)


def sample(n: int, d: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``n`` rows of ``d`` inputs, labels and nondecreasing steps."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    return X, (X[:, 0] > 0).astype(int), np.arange(1, n + 1)


@given(rows, st.integers(min_value=1, max_value=30), features, st.integers(0, 99))
@settings(max_examples=40, deadline=None)
def test_prompt_rows_set_the_request(h: int, n: int, d: int, seed: int) -> None:
    """Step prompt, then ask: whatever the history, the request has thinking on
    and capped, and room for an answer line per query row."""
    X, y, t = sample(h, d, seed)
    Xq, _, _ = sample(n, d, seed + 1)
    prompt = build_prompt(X, y, t, Xq, np.arange(h + 1, h + 1 + n))
    assert count_rows(prompt) == n
    body = QwenModel(thinking_budget=512).request(prompt)
    assert body["messages"] == [{"role": "user", "content": prompt}]
    assert body["max_tokens"] == 512 + qwen_model.ANSWER_MARGIN + 8 * n
    assert body["thinking_token_budget"] == 512
    assert body["chat_template_kwargs"] == {"enable_thinking": True}


counts = st.integers(min_value=0, max_value=10**6)


@given(st.text(), counts, counts, counts, counts, st.booleans())
@settings(max_examples=60, deadline=None)
def test_ask_reads_any_chat_reply(
    text: str, prompt: int, cached: int, out: int, thinking: int, tools: bool
) -> None:
    """Step ask: any reply's answer, tool use and token counts reach Astra's
    fields unchanged."""
    response = json.loads(chat(text, tools=tools))
    response["usage"] = {
        "prompt_tokens": prompt,
        "completion_tokens": out,
        "prompt_tokens_details": {"cached_tokens": cached},
        "completion_tokens_details": {"reasoning_tokens": thinking},
    }
    reply = read_chat(response)
    assert reply.text == text
    assert reply.used_tools is tools
    assert reply.failed is None
    assert reply.usage["input_tokens"] == prompt
    assert reply.usage["cached_input_tokens"] == cached
    assert reply.usage["output_tokens"] == out
    assert reply.usage["reasoning_output_tokens"] == thinking


@given(
    st.lists(
        st.lists(st.sampled_from([0, 1, None]), min_size=1, max_size=8),
        min_size=1,
        max_size=4,
    )
)
@settings(max_examples=40, deadline=None)
def test_predict_keeps_each_labeled_row(futures_: list[list[int | None]]) -> None:
    """Step predict: each future is one call, a row the reply labels takes
    that label, and a row it skips gets a label outside the classes."""
    replies = iter(
        "\n".join(f"{i},{label}" for i, label in enumerate(f, 1) if label is not None)
        for f in futures_
    )

    def answer(prompt: str) -> qwen_model.Reply:
        empty = dict.fromkeys(qwen_model.USAGE_FIELDS, 0)
        return qwen_model.Reply(next(replies), False, empty)

    qwen = QwenModel(max_concurrency=1, n_retries=0, backoff=0.0)
    qwen._call_once = answer  # type: ignore[method-assign]
    X, y, t = history()
    qwen.fit(X, y, t)
    # Each future starts below the last one's steps, so they split there.
    steps = np.concatenate(
        [np.arange(100 - 10 * k, 100 - 10 * k + len(f)) for k, f in enumerate(futures_)]
    )
    labels = qwen.predict(np.zeros((steps.size, 1)), steps)
    expected = [-1 if v is None else v for f in futures_ for v in f]
    # A future the reply leaves wholly unlabeled is a bad reply, all -1.
    np.testing.assert_array_equal(labels, expected)
    assert qwen.usage()["api_calls"] == len(futures_)


def test_gpu_seconds_count_calls_in_flight_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two calls that overlap count their union, and time with none in
    flight, such as a wait after a failed call, counts not at all."""
    clock = iter([0.0, 5.0, 20.0, 30.0])
    monkeypatch.setattr(qwen_model.time, "monotonic", lambda: next(clock))
    qwen = QwenModel()
    with qwen._busy(), qwen._busy():  # from 0 to 5
        pass
    # Ends at 5. The next call starts at 20 and ends at 30.
    with qwen._busy():
        pass
    assert qwen.usage()["gpu_seconds"] == 15.0


def test_every_usage_count_fits_the_result_schema() -> None:
    """Each count Qwen reports is a reading a result file may hold."""
    from importlib.resources import files

    schema = json.loads(files("prolearn").joinpath("result.schema.json").read_text())
    allowed = set(schema["$defs"]["readings"]["properties"])
    assert set(QwenModel().usage()) <= allowed


@given(
    n_rows=st.lists(st.integers(1, 12), min_size=1, max_size=4),
    size=st.integers(1, 5),
)
@settings(max_examples=40, deadline=None)
def test_chunk_splits_each_future_into_calls(n_rows: list[int], size: int) -> None:
    """Step chunk: each future's rows go out in consecutive calls of at most
    max_rows_per_call rows, numbered from 1, and every row keeps its label."""
    prompts: list[str] = []

    def answer(prompt: str) -> qwen_model.Reply:
        prompts.append(prompt)
        queries = prompt.split("i,t,x\n")[-1]
        rows = re.findall(r"^(\d+),\d+,(\S+)$", queries, re.MULTILINE)
        text = "\n".join(f"{i},{int(float(x) > 0)}" for i, x in rows)
        return qwen_model.Reply(text, False, dict.fromkeys(qwen_model.USAGE_FIELDS, 0))

    qwen = QwenModel(max_concurrency=1, n_retries=0, max_rows_per_call=size)
    qwen._call_once = answer  # type: ignore[method-assign]
    X, y, t = history()
    qwen.fit(X, y, t)
    steps = np.concatenate(
        [np.arange(100 - 20 * k, 100 - 20 * k + n) for k, n in enumerate(n_rows)]
    )
    inputs = np.where(np.arange(steps.size) % 3 == 0, 1.5, -0.5)[:, None]
    labels = qwen.predict(inputs, steps)
    np.testing.assert_array_equal(labels, (inputs[:, 0] > 0).astype(int))
    expected = [min(size, n - start) for n in n_rows for start in range(0, n, size)]
    assert [count_rows(p) for p in prompts] == expected
    assert all(p.split("i,t,x\n")[-1].startswith("1,") for p in prompts)
    assert qwen.usage()["api_calls"] == len(expected)


@pytest.mark.parametrize("rows", [0, -3, 1.5, 2.0, True, "20"])
def test_max_rows_per_call_must_be_a_positive_integer(rows: Any) -> None:
    """A cap that is not an integer of at least 1 is refused at construction."""
    with pytest.raises(ValueError, match="integer of at least 1"):
        QwenModel(max_rows_per_call=rows)


@pytest.mark.parametrize("rows", [0, 1.5, True])
def test_the_classifier_refuses_a_bad_cap_before_its_worker_starts(
    rows: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fit refuses a bad cap before the worker starts, as scikit-learn checks
    parameters at fit."""
    started: list[bool] = []

    def start(self: QwenClassifier) -> None:
        started.append(True)

    monkeypatch.setattr(QwenClassifier.__mro__[1], "_start", start)
    model = QwenClassifier(max_rows_per_call=rows)
    X, y, t = history()
    with pytest.raises(ValueError, match="integer of at least 1"):
        model.fit(X, y, t=t)
    assert started == []


def test_the_classifier_passes_max_rows_per_call() -> None:
    """The classifier hands the cap to its worker."""
    model = QwenClassifier(max_rows_per_call=20)
    assert model._worker_params()["max_rows_per_call"] == 20
