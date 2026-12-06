"""Submit runs to JHU's Skipjack cluster, for ``run.py --skipjack``.

One SSH session, over the login's shared socket, submits three Slurm jobs:

- an array with one task per arm and seed, each running ``run_settings.py
  --export --push`` into the cluster's results clone, which pushes each
  checkpoint as it is written, with the packages that the
  cluster's ``$PROLEARN_WITH`` names, such as a progress tracker, and with
  ``gpus`` GPUs per task when the sweep asks for them. A GPU task runs in
  a second environment with torch's CUDA build, and fails at once if torch
  finds no GPU, rather than train on the CPU,
- a 1-CPU pusher that starts with the array and runs ``push_runs.py --every
  10`` on that clone. It pushes what a push on write missed, such as the
  last write of a task, whose push Slurm stops when the task ends,
- a marker job, once the array ends however it ends, that tells the pusher to
  push one last time and stop.

Before that, the session makes a checkout of the commit on the cluster's
scratch, with its environment and the environment of each worker project in
``sync``, and the results clone if it is missing. It pushes what the clone
holds and brings it up to date with ``main``, so the tasks write into a clone
that tracks what ``main`` tracks. Tasks keep Hugging Face downloads in one
cache on scratch. The tasks and the pusher push with the cluster's write
deploy key. Every
job bills the account. Slurm holds the jobs itself, as ``--at``, ``--after``
and ``--hold`` ask, since the login that submits them expires.
"""

from __future__ import annotations

import shlex
from collections.abc import Sequence
from dataclasses import dataclass

HOST = "skipjack"
SCRATCH = "/weka/scratch/jhu/jvogels3"
# A scratch sweep keeps its code, checkpoints and result files here, one folder
# per topic.
SCRATCH_TOPICS = f"{SCRATCH}/prolearn-scratch"
# It exports its runs to $PROLEARN_SCRATCH_EXPORT/<topic>, which the cluster's
# ~/.profile sets to a folder that a dashboard mirrors to the Mac.
SCRATCH_EXPORT = "$PROLEARN_SCRATCH_EXPORT"
REPO = "$HOME/github/prolearn"
UV = "$HOME/.local/bin/uv"
KEY = "$HOME/.ssh/prolearn_deploy"
FETCH_URL = "https://github.com/neurodata/prolearn.git"
PUSH_URL = "git@github.com:neurodata/prolearn.git"
ACCOUNT = ("--account=jvogels3", "--comment=accept_cost")
# The partition of the pusher and the marker, and of an array without GPUs.
PARTITION = "low"
# The GPU partitions the account may use. An array with GPUs goes to all of
# them, and Slurm starts each task on whichever has room first. b300 refuses
# the account.
GPU_PARTITIONS = ("l40s", "rtx6000", "a100", "h100", "h200", "b200")
# Tasks start this many seconds apart: uv's shared cache on weka failed a task
# with "Text file busy" when the tasks of a sweep started at once.
STAGGER = 30
PUSHER_TIME = "3-00:00:00"
JOBS = "jobs:"
# On Linux the torch extra installs torch's CPU build and torch-cuda its CUDA
# build. The two conflict, so a GPU sweep keeps its own environment beside the
# checkout's .venv, which the pusher uses.
CUDA_ENV = ".venv-cuda"
CUDA_EXTRAS = "--extra torch-cuda --extra plot --extra benchmarks"
# Fails a GPU task whose torch sees no GPU, which --device auto would
# otherwise run on the CPU while the GPU sits idle.
CUDA_CHECK = (
    'import sys, torch; sys.exit(None if torch.cuda.is_available() else "torch '
    'sees no GPU")'
)

# Bash that turns $PROLEARN_WITH, as the job's environment holds it, into
# ``--with`` options for ``uv run``, as run.py does on the Mac. The packages
# are paths on the cluster, so the cluster's own ~/.profile names them.
WITH = (
    "WITH=()\n"
    'IFS=: read -ra PACKAGES <<< "${PROLEARN_WITH:-}"\n'
    'for package in ${PACKAGES[@]+"${PACKAGES[@]}"}; do\n'
    '  if [ -n "$package" ]; then WITH+=(--with "$package"); fi\n'
    "done\n"
)


@dataclass(frozen=True)
class Sweep:
    """What one submission runs, and how Slurm schedules it."""

    setting: str
    sha: str
    tasks: list[tuple[str, int]]
    cpus: int = 4
    time: str = "12:00:00"
    gpus: int = 0
    partition: str = PARTITION
    sync: Sequence[str] = ()
    begin: str | None = None
    after: Sequence[str] = ()
    hold: bool = False
    issue: int | None = None
    last_only: bool = False
    scratch: str | None = None

    @property
    def name(self) -> str:
        """The jobs' name: the setting and the commit, and the issue if any,
        or for a scratch sweep its topic and setting."""
        if self.scratch:
            return f"s-{self.scratch}-{self.setting}"
        name = f"{self.setting}-{self.sha[:7]}"
        return f"q{self.issue}-{name}" if self.issue else name


def options(sweep: Sweep) -> list[str]:
    """The ``sbatch`` options that schedule the array."""
    found = []
    if sweep.begin:
        found.append(f"--begin={sweep.begin}")
    if sweep.after:
        found.append(f"--dependency=afterok:{':'.join(sweep.after)}")
    if sweep.hold:
        found.append("--hold")
    return found


def _sbatch(
    variable: str,
    flags: Sequence[str],
    body: str,
    after: str = "",
    partition: str = PARTITION,
) -> str:
    """Bash that submits ``body`` with ``flags`` and keeps its job id.

    ``after`` is a dependency on the array, left unquoted so Bash fills in
    ``$array``.
    """
    line = shlex.join(
        ["sbatch", "--parsable", *ACCOUNT, f"--partition={partition}", *flags]
    )
    if after:
        line += f' "--dependency={after}:$array"'
    head = "#!/bin/bash\nset -euo pipefail\n"
    return f"{variable}=$({line} <<'SBATCH'\n{head}{body}SBATCH\n)\n"


def script(sweep: Sweep) -> str:
    """The Bash the login node runs to set up and submit the sweep.

    It prints a last line ``jobs: <array> <pusher> <marker>``.
    """
    code = f"{SCRATCH}/prolearn-code/{sweep.sha}"
    results = f"{SCRATCH}/prolearn-results"
    logs = f"{SCRATCH}/slurm/logs"
    marker = f"{SCRATCH}/slurm/{sweep.name}.done"
    env = (
        f'export GIT_SSH_COMMAND="ssh -i {KEY} -o IdentitiesOnly=yes"\n'
        f"export UV_CACHE_DIR={SCRATCH}/uv-cache\n"
    )
    one = f"--output={logs}/%x-%j.out", f"--error={logs}/%x-%j.err"
    pusher = (
        f"{env}cd {code}\n"
        f"{UV} run --no-sync python experiments/push_runs.py {results} "
        f"--every 10 --until {marker}\n"
    )
    task = _task(
        sweep,
        code,
        out=f"{SCRATCH}/prolearn-out/{sweep.name}",
        tail=f"--export {results} --push --runs {SCRATCH}/prolearn-runs",
    )
    return _setup(sweep, code, env, logs) + (
        f"if [ ! -d {results}/.git ]; then\n"
        f"  git clone -q --filter=blob:none --sparse {PUSH_URL} {results}\n"
        f"  git -C {results} sparse-checkout set runs\n"
        "fi\n"
        f'git -C {results} config user.name "skipjack runs"\n'
        f"git -C {results} config user.email jvogels3@skipjack.invalid\n"
        # Bring the clone up to date before any task writes to it. A clone
        # far behind main failed to rebase over files a task was writing.
        f"(cd {code} && {UV} run --no-sync python experiments/push_runs.py "
        f"{results})\n"
        f"rm -f {marker}\n"
        + _sbatch("array", _flags(sweep, logs), task, partition=sweep.partition)
        + _sbatch(
            "pusher",
            [
                f"--job-name={sweep.name}-push",
                "--cpus-per-task=1",
                f"--time={PUSHER_TIME}",
                *one,
            ],
            pusher,
            after="after",
        )
        + _sbatch(
            "marker",
            [
                f"--job-name={sweep.name}-done",
                "--cpus-per-task=1",
                "--time=00:05:00",
                *one,
            ],
            f"touch {marker}\n",
            after="afterany",
        )
        + f'echo "{JOBS} $array $pusher $marker"\n'
    )


def scratch_script(sweep: Sweep) -> str:
    """The Bash the login node runs to set up and submit a scratch sweep.

    The sweep runs a snapshot commit, fetched from ``refs/scratch/<sha>``. It keeps
    its code, checkpoints and result file under ``SCRATCH_TOPICS/<topic>``, and
    exports its runs to ``$PROLEARN_SCRATCH_EXPORT/<topic>``. It stops before any
    setup if the cluster's ``~/.profile`` leaves that unset. It pushes nothing, so
    it submits the array alone, with no pusher or marker. Each task replaces the
    earlier run of its arm and seed, and files its progress under
    ``scratch/<topic>/<setting>``. Checkpoints sit in a folder per commit, so a run
    of changed code never resumes from a run of the old.

    It prints a last line ``jobs: <array>``.
    """
    if not sweep.scratch:
        raise ValueError("a scratch sweep needs a topic")
    topic = f"{SCRATCH_TOPICS}/{sweep.scratch}"
    code = f"{topic}/code/{sweep.sha}"
    logs = f"{SCRATCH}/slurm/logs"
    env = f"export UV_CACHE_DIR={SCRATCH}/uv-cache\n"
    track = shlex.quote(f"scratch/{sweep.scratch}/{sweep.setting}")
    task = _task(
        sweep,
        code,
        out=f"{topic}/out",
        tail=(
            f"--export {SCRATCH_EXPORT}/{sweep.scratch} "
            f"--runs {topic}/checkpoints/{sweep.sha} --replace --track-as {track}"
        ),
    )
    need = ': "${PROLEARN_SCRATCH_EXPORT:?set it in ~/.profile on the cluster}"\n'
    return (
        _setup(sweep, code, need + env, logs, ref=f"refs/scratch/{sweep.sha}")
        + _sbatch("array", _flags(sweep, logs), task, partition=sweep.partition)
        + f'echo "{JOBS} $array"\n'
    )


def _flags(sweep: Sweep, logs: str) -> list[str]:
    """The ``sbatch`` options of the array."""
    return [
        f"--job-name={sweep.name}",
        f"--cpus-per-task={sweep.cpus}",
        f"--time={sweep.time}",
        f"--array=0-{len(sweep.tasks) - 1}",
        *([f"--gres=gpu:{sweep.gpus}"] if sweep.gpus else []),
        f"--output={logs}/%x-%A_%a.out",
        f"--error={logs}/%x-%A_%a.err",
        *options(sweep),
    ]


def _setup(sweep: Sweep, code: str, env: str, logs: str, ref: str | None = None) -> str:
    """Bash that makes the checkout of the commit at ``code``, with its
    environments, fetching the commit, or else ``ref``, from GitHub."""
    q = shlex.quote
    ref = ref or f"refs/tags/run/{sweep.sha}"
    return (
        "set -euo pipefail\n"
        f"{env}"
        f"mkdir -p {logs} {code.rsplit('/', 1)[0]}\n"
        f"git -C {REPO} fetch -q {FETCH_URL} {sweep.sha} || "
        f"git -C {REPO} fetch -q {FETCH_URL} {ref}\n"
        f"[ -d {code} ] || git -C {REPO} worktree add -q --detach {code} {sweep.sha}\n"
        f"(cd {code} && {UV} sync -q --locked "
        "--extra torch --extra plot --extra benchmarks)\n"
        + (
            f"(cd {code} && UV_PROJECT_ENVIRONMENT={code}/{CUDA_ENV} "
            f"{UV} sync -q --locked {CUDA_EXTRAS})\n"
            if sweep.gpus
            else ""
        )
        # A worker's environment is made once here, not by tasks at once.
        + "".join(
            f"(cd {code} && {UV} sync -q --locked --project {q(project)})\n"
            for project in sweep.sync
        )
    )


def _task(sweep: Sweep, code: str, out: str, tail: str) -> str:
    """Bash for one array task: run its arm and seed from ``code``, writing the
    result file in ``out``, with ``tail`` ending the command."""
    q = shlex.quote
    arms = " ".join(q(arm) for arm, _ in sweep.tasks)
    seeds = " ".join(str(seed) for _, seed in sweep.tasks)
    return (
        f"ARMS=({arms})\nSEEDS=({seeds})\n"
        "ARM=${ARMS[$SLURM_ARRAY_TASK_ID]}\nSEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}\n"
        f"sleep $((SLURM_ARRAY_TASK_ID * {STAGGER}))\n"
        "export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK "
        "MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK\n"
        f"export UV_CACHE_DIR={SCRATCH}/uv-cache\n"
        f'export GIT_SSH_COMMAND="ssh -i {KEY} -o IdentitiesOnly=yes"\n'
        f"export HF_HOME={SCRATCH}/hf-cache\n"
        f"cd {code}\n"
        'echo "$ARM seed $SEED on $(hostname)"\n'
        + (
            f"export UV_PROJECT_ENVIRONMENT={code}/{CUDA_ENV}\n"
            f"{UV} run --no-sync python -c {q(CUDA_CHECK)}\n"
            if sweep.gpus
            else ""
        )
        + f"{WITH}"
        f'{UV} run --no-sync ${{WITH[@]+"${{WITH[@]}}"}} '
        f"python experiments/run_settings.py {q(sweep.setting)} {out} "
        f'--arms "$ARM" --seeds "$SEED" --device {"auto" if sweep.gpus else "cpu"} '
        f"{tail}"
        f"{' --last-only' if sweep.last_only else ''}\n"
    )


def job_ids(output: str) -> list[str]:
    """The job ids the script printed, array first."""
    for line in reversed(output.splitlines()):
        if line.startswith(JOBS):
            return line.removeprefix(JOBS).split()
    raise ValueError(f"no job ids in the cluster's output:\n{output}")
