"""Qwen3.5-0.8B, labeling each future in context, on a local vLLM server.

This module needs only NumPy, so the tests import it without vLLM.

The model is Astra's, from ``astra_model``, with the model swapped: the same
prompt, the same ``i,y`` reply format, the same retry rule for bad replies
and the same rule for failed calls. Only how a call reaches the model
differs. The first call starts ``vllm serve`` on a free local port, on this
machine's GPU, and each call posts to its chat endpoint, at most
``max_concurrency`` at a time. Thinking is on, and vLLM ends it at
``thinking_budget`` tokens, after which the model writes its answer.

A reply cut off at its token limit is still read: the rows it labels count,
and a reply with no usable ``i,y`` line is bad, as for Astra. A call that
fails outright, such as on a lost connection or a server error, waits and
tries again, and raises after ``n_failures`` in a row. A request the server
refuses, such as one too long for the model's context, or a server that has
exited, raises at once.

Each call's tokens are counted, and its FLOPs estimated as 2 per language
model parameter per token, prompt and reply alike. The wall-clock seconds
while at least one call is in flight are counted as ``gpu_seconds``, which
leaves out the server's start and the waits after failed calls. Nothing is
priced. The server's memory, host and GPU, is read with psutil and NVML,
which vLLM installs, once it is healthy and after each call, and reported
through :meth:`QwenModel.peak_memory`.
"""

from __future__ import annotations

import atexit
import contextlib
import importlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Generator, Sequence
from typing import Any

from astra_model import USAGE_FIELDS, AstraModel, Reply, Usage

# The steps of docs/algorithms/in-context.md: learn, prompt and predict are
# Astra's, inherited from AstraModel, where their tags sit. Ask is Astra's
# loop around this module's call, tagged where the call reaches the server.

# The language model's parameters in Qwen/Qwen3.5-0.8B's safetensors, without
# the vision encoder (100,592,896) and the multi-token prediction head
# (20,452,864), which a text-only server never runs. Counted from the
# checkpoint's header on 2026-12-03.
LANGUAGE_PARAMETERS = 752_393_024
# Room for the answer after the thinking: tokens per query row, and a margin
# for the end of the thinking and the reply's opening.
TOKENS_PER_ROW = 8
ANSWER_MARGIN = 64
# The bytes of one weight in each type vLLM may load.
DTYPE_BYTES = {"bfloat16": 2, "float16": 2, "half": 2, "float32": 4, "float": 4}


def count_rows(prompt: str) -> int:
    """The query rows of a prompt :func:`astra_model.build_prompt` wrote."""
    lines = prompt.rstrip("\n").split("\n")
    header = max(i for i, line in enumerate(lines) if line.startswith("i,t,"))
    return len(lines) - 1 - header


def read_chat(response: dict[str, Any]) -> Reply:
    """Read a chat completion: its answer, any tool use and its usage.

    The answer is the first choice's message content. The thinking, which
    vLLM's reasoning parser moves to its own field, is not read. A tool call
    marks the reply as having used tools, which a request without tools
    should never have. A reply cut off at its token limit is not a failure.
    """
    choices = response.get("choices") or []
    if not choices:
        raise ValueError("the response has no choices")
    message = choices[0].get("message") or {}
    text = message.get("content")
    used_tools = bool(message.get("tool_calls"))
    usage = response.get("usage") or {}
    counts = dict.fromkeys(USAGE_FIELDS, 0)
    counts["input_tokens"] = int(usage.get("prompt_tokens") or 0)
    counts["cached_input_tokens"] = int(
        (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    )
    counts["output_tokens"] = int(usage.get("completion_tokens") or 0)
    counts["reasoning_output_tokens"] = int(
        (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    )
    return Reply(text if isinstance(text, str) else None, used_tools, counts)


def gpu_memory(pids: set[int]) -> int | None:
    """The GPU memory these processes hold, from NVML, or None if unknown.

    None when NVML is missing or fails, or when it lists none of them, as in
    a container whose process ids NVML does not share.
    """
    try:
        pynvml: Any = importlib.import_module("pynvml")
    except ImportError:
        return None
    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError:
        return None
    try:
        held, found = 0, False
        for index in range(pynvml.nvmlDeviceGetCount()):
            device = pynvml.nvmlDeviceGetHandleByIndex(index)
            for process in pynvml.nvmlDeviceGetComputeRunningProcesses(device):
                if process.pid in pids and process.usedGpuMemory:
                    held += int(process.usedGpuMemory)
                    found = True
        return held if found else None
    except pynvml.NVMLError:
        return None
    finally:
        pynvml.nvmlShutdown()


def tree_memory(pid: int) -> tuple[int | None, int | None]:
    """The RSS of a process and its descendants, and the GPU memory they hold.

    Either is None when it cannot be read, as without psutil.
    """
    try:
        psutil: Any = importlib.import_module("psutil")
    except ImportError:
        return None, None
    try:
        root = psutil.Process(pid)
        processes = [root, *root.children(recursive=True)]
    except psutil.Error:
        return None, None
    rss = 0
    for process in processes:
        try:
            rss += int(process.memory_info().rss)
        except psutil.Error:
            continue
    return rss, gpu_memory({process.pid for process in processes})


def free_port() -> int:
    """A port that no process on this machine listens on now."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def stop(server: subprocess.Popen[bytes], wait: float = 30.0) -> None:
    """End the server, politely first. vLLM ends its engine's processes."""
    for sent in (signal.SIGTERM, signal.SIGKILL):
        if server.poll() is not None:
            return
        try:
            server.send_signal(sent)
            server.wait(wait)
            return
        except ProcessLookupError:
            return
        except subprocess.TimeoutExpired:
            continue


class QwenModel(AstraModel):
    """Qwen3.5-0.8B's labels for each future, from the history in context.

    Parameters
    ----------
    model : str, default="Qwen/Qwen3.5-0.8B"
        The Hugging Face checkpoint vLLM serves.
    thinking_budget : int, default=2048
        The most thinking tokens per call. At the cap vLLM ends the
        thinking and the model writes its answer. Zero turns thinking off.
    temperature, top_p, top_k, presence_penalty : float, int
        The sampling settings. By default the model card's for thinking
        mode: 0.6, 0.95, 20 and 1.5.
    seed : int, default=0
        The server's seed. Calls carry none of their own, so a bad reply
        asked again can get a different answer. Calls in flight together
        share the server's random state, so a run need not repeat exactly.
    n_retries, n_failures, backoff, call_timeout, max_concurrency
        As for :class:`astra_model.AstraModel`. ``max_concurrency``
        defaults to 4.
    parameters : int, default=752393024
        The language model's parameters, for the FLOPs estimate.
    dtype : str, default="bfloat16"
        The weights' type on the GPU.
    max_model_len : int, optional
        The longest prompt and reply vLLM serves. By default the model's.
    vllm : str, default="vllm"
        The ``vllm`` command.
    start_timeout : float, default=1800.0
        The seconds the server may take to start, with any download of
        the weights.
    server_args : sequence of str, default=()
        More arguments for ``vllm serve``.
    api_base : str, optional
        A running server's address, such as ``http://127.0.0.1:8000/v1``.
        By default the model starts its own.
    """

    def __init__(
        self,
        model: str = "Qwen/Qwen3.5-0.8B",
        thinking_budget: int = 2048,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 20,
        presence_penalty: float = 1.5,
        seed: int = 0,
        n_retries: int = 2,
        n_failures: int = 5,
        backoff: float = 30.0,
        call_timeout: float = 1800.0,
        max_concurrency: int = 4,
        max_rows_per_call: int | None = None,
        parameters: int = LANGUAGE_PARAMETERS,
        dtype: str = "bfloat16",
        max_model_len: int | None = None,
        vllm: str = "vllm",
        start_timeout: float = 1800.0,
        server_args: Sequence[str] = (),
        api_base: str | None = None,
        constrain_reply: bool = False,
        prompt_hint: str | None = None,
        history_window: int | None = None,
        max_num_seqs: int | None = None,
        tensor_parallel_size: int = 1,
    ) -> None:
        super().__init__(
            model=model,
            n_retries=n_retries,
            n_failures=n_failures,
            backoff=backoff,
            call_timeout=call_timeout,
            max_concurrency=max_concurrency,
            max_rows_per_call=max_rows_per_call,
            prices=dict.fromkeys(("input", "cached_input", "cache_write", "output"), 0),
        )
        self.backend = "vllm"
        self.thinking_budget = thinking_budget
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.presence_penalty = presence_penalty
        self.seed = seed
        self.parameters = parameters
        self.dtype = dtype
        self.max_model_len = max_model_len
        self.vllm = vllm
        self.start_timeout = start_timeout
        self.server_args = list(server_args)
        # Force the reply to be exactly one i,y line per row, 1 to n.
        self.constrain_reply = constrain_reply
        self.prompt_hint = prompt_hint
        self.history_window = history_window
        self.max_num_seqs = max_num_seqs
        self.tensor_parallel_size = tensor_parallel_size
        self.base = None if api_base is None else api_base.rstrip("/")
        self.server: subprocess.Popen[bytes] | None = None
        self._start_lock = threading.Lock()
        self._gpu_seconds = 0.0
        self._busy_lock = threading.Lock()
        self._in_flight = 0
        self._busy_since = 0.0
        self._tokens_counted = 0.0
        self._memory_lock = threading.Lock()
        self._peak_rss: int | None = None
        self._peak_device: int | None = None

    # The server.

    def server_command(self, port: int) -> list[str]:
        """The ``vllm serve`` command, text only, with Qwen3's reasoning parser."""
        command = [
            self.vllm,
            "serve",
            self.model,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--dtype",
            self.dtype,
            "--seed",
            str(self.seed),
            "--reasoning-parser",
            "qwen3",
            "--language-model-only",
        ]
        if self.max_model_len is not None:
            command += ["--max-model-len", str(self.max_model_len)]
        if self.max_num_seqs is not None:
            command += ["--max-num-seqs", str(self.max_num_seqs)]
        if self.tensor_parallel_size > 1:
            command += ["--tensor-parallel-size", str(self.tensor_parallel_size)]
        return command + self.server_args

    def _start_server(self) -> str:
        """Start the server once, wait until it is healthy, and return its address."""
        with self._start_lock:
            if self.base is not None:
                return self.base
            port = free_port()
            # vLLM locks each download with a file in the temporary folder,
            # named for the model alone. On a shared node another account's
            # lock there stops the server, so it gets a folder of its own.
            scratch = tempfile.mkdtemp(prefix="qwen-vllm-")
            atexit.register(shutil.rmtree, scratch, True)
            # In the worker's process group, so the parent's kill of the
            # worker's group, which skips atexit, frees the GPU too. Its output
            # goes to this worker's standard error, the run's log.
            server = subprocess.Popen(
                self.server_command(port),
                stdin=subprocess.DEVNULL,
                stdout=sys.stderr,
                stderr=sys.stderr,
                env={**os.environ, "TMPDIR": scratch},
            )
            self.server = server
            atexit.register(stop, server)
            root = f"http://127.0.0.1:{port}"
            deadline = time.monotonic() + self.start_timeout
            while True:
                if server.poll() is not None:
                    raise RuntimeError(
                        f"vllm serve exited with {server.returncode} while starting"
                    )
                try:
                    with urllib.request.urlopen(f"{root}/health", timeout=5) as answer:
                        if answer.status == 200:
                            break
                except (urllib.error.URLError, TimeoutError, OSError):
                    pass
                if time.monotonic() > deadline:
                    stop(server)
                    raise RuntimeError(
                        f"vllm serve was not healthy after {self.start_timeout} s"
                    )
                time.sleep(2.0)
            self.base = f"{root}/v1"
            self._sample_memory()
            return self.base

    def _sample_memory(self) -> None:
        """Keep the server's largest host and GPU memory read so far."""
        if self.server is None:
            return
        rss, device = tree_memory(self.server.pid)
        with self._memory_lock:
            if rss is not None:
                self._peak_rss = max(self._peak_rss or 0, rss)
            if device is not None:
                self._peak_device = max(self._peak_device or 0, device)

    def peak_memory(self) -> tuple[int | None, int | None]:
        """Return the server's peak RSS and GPU memory, each None if unread.

        A server this model did not start, at ``api_base``, is not read.
        """
        self._sample_memory()
        return self._peak_rss, self._peak_device

    def close(self) -> None:
        """Stop the server this model started."""
        if self.server is not None:
            stop(self.server)

    # The calls.

    def request(self, prompt: str) -> dict[str, Any]:
        """The chat request for one prompt, with thinking capped or off."""
        rows = count_rows(prompt)
        thinking = self.thinking_budget > 0
        call = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.thinking_budget + ANSWER_MARGIN + TOKENS_PER_ROW * rows,
            "chat_template_kwargs": {"enable_thinking": thinking},
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "presence_penalty": self.presence_penalty,
        }
        if thinking:
            call["thinking_token_budget"] = self.thinking_budget
        if self.constrain_reply:
            call["structured_outputs"] = {
                "regex": "".join(f"{i},[01]\\n" for i in range(1, rows + 1))
            }
        return call

    def _call_once(self, prompt: str) -> Reply:
        """Post the prompt to the server's chat endpoint.

        A status of 408, 429 or 5xx, a lost connection, a timeout or a
        response that cannot be read fails the call, so it is tried again.
        Another status, such as 400 for a prompt longer than the context,
        raises at once, as does a server that has exited.
        """
        empty = dict.fromkeys(USAGE_FIELDS, 0)
        base = self._start_server()
        if self.server is not None and self.server.poll() is not None:
            raise RuntimeError(f"vllm serve exited with {self.server.returncode}")
        request = urllib.request.Request(
            f"{base}/chat/completions",
            data=json.dumps(self.request(prompt)).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        # step: in_context.ask
        try:
            with (
                self._busy(),
                urllib.request.urlopen(request, timeout=self.call_timeout) as answer,
            ):
                response = json.loads(answer.read())
        except urllib.error.HTTPError as error:
            detail = f"HTTP {error.code}: {error.read()[:300]!r}"
            if error.code in (408, 429) or error.code >= 500:
                return Reply(None, False, empty, detail)
            raise RuntimeError(f"vllm refused the call, {detail}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            return Reply(None, False, empty, f"no response: {type(error).__name__}")
        except (UnicodeDecodeError, json.JSONDecodeError):
            return Reply(None, False, empty, "the response was not JSON")
        self._sample_memory()
        try:
            return read_chat(response)
        except (AttributeError, TypeError, ValueError):
            return Reply(None, False, empty, "the response had an unknown shape")

    @contextlib.contextmanager
    def _busy(self) -> Generator[None]:
        """Count the wall-clock seconds while at least one call is in flight.

        Calls in flight together count once, and the server's start and the
        waits between failed calls, which leave the GPU idle, not at all.
        """
        with self._busy_lock:
            if self._in_flight == 0:
                self._busy_since = time.monotonic()
            self._in_flight += 1
        try:
            yield
        finally:
            with self._busy_lock:
                self._in_flight -= 1
                if self._in_flight == 0:
                    self._gpu_seconds += time.monotonic() - self._busy_since

    def _dollars(self, usage: Usage) -> float:
        return 0.0

    def usage(self) -> dict[str, float]:
        """Return the tokens, calls and GPU-seconds so far. Nothing is priced."""
        totals = super().usage()
        totals.pop("api_dollars", None)
        totals["gpu_seconds"] = self._gpu_seconds
        return totals

    def model_size(self) -> tuple[int, int] | None:
        """Return the language model's weights and their bytes in ``dtype``.

        None for a ``dtype`` whose size is not known here, such as "auto".
        """
        if self.dtype not in DTYPE_BYTES:
            return None
        return self.parameters, self.parameters * DTYPE_BYTES[self.dtype]

    def count_flops(self, call: str, **arrays: Any) -> float:
        """Estimate a call's FLOPs: 2 per parameter per token since the last.

        A training call only keeps the history, so it costs none.
        """
        totals = self._usage.totals
        tokens = totals["input_tokens"] + totals["output_tokens"]
        new, self._tokens_counted = tokens - self._tokens_counted, tokens
        if call in ("fit", "partial_fit"):
            return 0.0
        return 2.0 * self.parameters * new
