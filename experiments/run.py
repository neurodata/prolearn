"""Run arms of a setting from a commit, after a review, as pueue jobs.

    uv run python experiments/run.py linear-drift-steep batch-mlp --seeds 0-4

It refuses changes not yet committed, since the jobs run the commit, not the
working tree. A commit not yet on ``main`` is pushed to its branch, tagged
``run/<sha>`` on the remote so it outlives the branch, and reviewed by a
model from another lab before any job starts: ``commit-review`` writes the
review to ``runs/_reviews/<sha>.md`` in the results clone, and the jobs wait
on it and run only if it passes. A commit on ``main`` was reviewed with its
pull request, and runs at once. A failed review stops later runs of that
commit too, until the code is fixed and committed again.

The jobs run from a checkout of the commit, ``$PROLEARN_CODE/<sha>``, by
default ``~/prolearn-code/<sha>``, never from a working tree. Each arm and
seed is one pueue job. An arm on a Transformer runs in the group ``metal``,
on the GPU if there is one, unless ``--cpu``. Every other arm runs in the
group ``experiments``. Each job runs ``run_settings.py --export`` into the
results clone, ``$PROLEARN_RESULTS``, by default ``~/github/prolearn-results``,
which ``push_runs.py`` pushes after each write, and its launchd agent every
10 seconds. A missing clone is made, with ``runs/`` alone.

``--at`` holds the jobs until a time, as ``pueue add --delay`` reads it.
``--after`` holds them until pueue jobs end well. ``--hold`` leaves them
stashed until ``pueue enqueue``. ``--dry-run`` prints what it would do.

``--skipjack`` runs the arms on JHU's Skipjack cluster instead, through the
login's shared SSH socket, so ``ssh skipjack`` must be logged in. A commit
that needs a review is reviewed first, on this machine, and nothing is
submitted unless it passes. Then one Slurm array runs a task per arm and
seed, each with ``--cpus`` CPUs and ``--time``, on the CPU. Each task pushes
each checkpoint as it is written, and a job beside the array pushes what
those pushes missed, every 10 seconds. ``--gpu`` adds one whole GPU to each
task, and a Transformer trains on it. It refuses an arm that cannot use a GPU.
Its array goes to every GPU partition the account may use, and Slurm starts
each task on the first with room, unless ``--partition`` names others,
comma-separated. An arm that needs a GPU, such as ``batch-qwen``, runs only
with ``--skipjack --gpu``. See ``run_skipjack.py``. There,
``--at`` is ``sbatch --begin``, ``--after`` takes Slurm job ids for
``--dependency=afterok``, and ``--hold`` is ``sbatch --hold``, released with
``scontrol release``. Every job bills the account.

Each job keeps its checkpoints in ``$PROLEARN_RUNS``, by default
``$PROLEARN_CODE/checkpoints``, outside every checkout. ``--issue N`` starts
each job's label with ``qN``.

``--show`` marks arms shown in ``runs/<setting>/status.toml`` in the results
clone, so the docs draw them, and pushes it. It refuses an arm with a seed of
``--seeds`` missing or unfinished, or with any of its seeds unfinished, run
on code not committed, or run from a commit neither on ``main`` nor reviewed
with a pass. ``--drop REASON``
marks arms dropped, with the reason. Neither queues a job.

``$PROLEARN_WITH`` names packages to add to each job's environment, such as a
progress tracker, separated by ``:``.

``--scratch TOPIC`` prototypes: it runs the working tree as it is, with no
commit on the branch, no review and nothing written to ``runs/``. It writes a
snapshot commit of the working tree, tracked and untracked files alike,
without touching the branch or the index, and pushes it to
``refs/scratch/<sha>``, so each scratch run records a commit it can be rerun
from. The same working tree always makes the same snapshot. Seeds default to
``0``. On the Mac each job runs in the pueue group ``scratch`` and writes
under ``$PROLEARN_SCRATCH/<topic>``, by default ``$PROLEARN_CODE/scratch``:
its runs in ``runs/``, as ``--export`` writes them, its result file in
``out/``, and its checkpoints in ``checkpoints/<sha>/``, so changed code never
resumes from a run of the old. With ``--skipjack`` the array runs the snapshot
on Skipjack, as ``run_skipjack.scratch_script`` describes, with no pusher.
Each job replaces the earlier run of its arm and seed, and files its progress
under ``scratch/<topic>/<setting>``. A result worth keeping is merged through
a pull request and rerun without ``--scratch``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from push_runs import push
from run_files import DROPPED, SHOWN, finished, read_status, write_status
from run_skipjack import (
    GPU_PARTITIONS,
    HOST,
    PARTITION,
    Sweep,
    job_ids,
    scratch_script,
    script,
)

REMOTE = "origin"
MAIN = "main"
# The SSH alias of the Mac's write deploy key, which the ruleset on main lets
# push runs/ without a pull request. Its ~/.ssh/config entry is in #196.
URL = "git@github-prolearn-runs:neurodata/prolearn.git"
EXTRAS = ("torch", "plot", "benchmarks")
# The arms that need a GPU, each with its worker's folder in benchmarks/.
GPU_ARMS = {
    "batch-qwen": "qwen",
    "batch-gemma": "gemma",
    "batch-qwen-constrained": "qwen",
    "batch-gemma-constrained": "gemma",
    "batch-gemma-e2b-longthink-constrained": "gemma",
    "batch-gemma-e2b-xlthink-constrained": "gemma",
    "batch-qwen2b-constrained": "qwen",
    "batch-gemma-e4b-constrained": "gemma",
    "batch-gemma-e4b-longthink-constrained": "gemma",
    "batch-gemma-e4b-xlthink-constrained": "gemma",
    "batch-qwen2b-think-constrained": "qwen",
    "batch-qwen4b-think-constrained": "qwen",
    "batch-qwen9b-hint-constrained": "qwen",
    "batch-qwen9b-oracle-constrained": "qwen",
    "batch-qwen9b-think-constrained": "qwen",
    "batch-qwen9b-think-oracle-constrained": "qwen",
    "batch-qwen4b-constrained": "qwen",
    "batch-qwen9b-constrained": "qwen",
    "batch-gemma12b-constrained": "gemma",
    "batch-gemma12b-longthink-constrained": "gemma",
    "batch-gemma12b-xlthink-constrained": "gemma",
    "batch-gemma26b-constrained": "gemma",
    "batch-gemma26b-longthink-constrained": "gemma",
    "batch-gemma26b-xlthink-constrained": "gemma",
    "batch-qwen27b-constrained": "qwen",
    "batch-gemma31b-constrained": "gemma",
    "batch-gemma31b-oracle-constrained": "gemma",
    "batch-gemma31b-think-constrained": "gemma",
    "batch-gemma31b-longthink-constrained": "gemma",
    "batch-gemma31b-longthink-oracle-constrained": "gemma",
    "batch-qwen35b-constrained": "qwen",
    "batch-qwen122b-constrained": "qwen",
    "batch-qwen122b-think-oracle-constrained": "qwen",
    "batch-qwen9b-longthink-oracle-constrained": "qwen",
    "batch-qwen9b-xlthink-oracle-constrained": "qwen",
    "batch-qwen9b-longthink-constrained": "qwen",
    "batch-qwen9b-xlthink-constrained": "qwen",
    "batch-qwen122b-longthink-oracle-constrained": "qwen",
    "batch-qwen122b-longthink-constrained": "qwen",
    "batch-qwen122b-xlthink-constrained": "qwen",
    "batch-qwen122b-xlthink-w50-constrained": "qwen",
    "batch-qwen397b-constrained": "qwen",
}
# The kinds of model that run on a task's GPU: Transformers through torch, and
# language models through their worker's server. --gpu refuses other arms,
# which would leave a billed GPU idle.
GPU_KINDS = ("Transformer", "LLM")
REVIEWS = "reviews"
SCRATCH_GROUP = "scratch"
SCRATCH_REF = "refs/scratch"
# A snapshot's author and dates are fixed, so one working tree always makes
# one commit, and a repeat run reuses its checkout and environments.
SNAPSHOT_ENV = (
    "GIT_AUTHOR_NAME=prolearn scratch",
    "GIT_AUTHOR_EMAIL=scratch@prolearn.invalid",
    "GIT_AUTHOR_DATE=@0 +0000",
    "GIT_COMMITTER_NAME=prolearn scratch",
    "GIT_COMMITTER_EMAIL=scratch@prolearn.invalid",
    "GIT_COMMITTER_DATE=@0 +0000",
)
TOPIC = re.compile(r"[a-z0-9][a-z0-9-]*")
REVIEW = "commit-review"
PASS = "Verdict: PASS"
FAIL = "Verdict: FAIL"
KINDS = """
import json, sys
sys.path.insert(0, "experiments")
import run_settings as r
setting = r.SETTINGS[sys.argv[1]]
arms = {arm: r.ARMS[arm][1] for arm in setting["arms"]}
print(json.dumps({"arms": arms, "seeds": [r.SEEDS.start, r.SEEDS.stop]}))
"""


class Refused(Exception):
    """A reason the runs cannot start."""


@dataclass
class Shell:
    """Runs commands, or only records them with ``dry``.

    In a dry run, commands that change nothing still run, so the plan it
    prints is the real one.
    """

    dry: bool = False
    log: list[list[str]] = field(default_factory=list)

    def read(
        self, cmd: Sequence[str], cwd: Path | None = None, stdin: str | None = None
    ) -> str:
        """Run a command that changes nothing, and return what it prints."""
        done = subprocess.run(
            list(cmd), cwd=cwd, check=True, capture_output=True, text=True, input=stdin
        )
        return done.stdout.strip()

    def ok(self, cmd: Sequence[str], cwd: Path | None = None) -> bool:
        """Whether a command that changes nothing succeeds."""
        done = subprocess.run(list(cmd), cwd=cwd, capture_output=True, text=True)
        return done.returncode == 0

    def change(
        self, cmd: Sequence[str], cwd: Path | None = None, stdin: str | None = None
    ) -> str:
        """Run a command that changes something, unless dry, and log it."""
        self.log.append(list(cmd))
        if self.dry:
            print("would run:", shlex.join(cmd))
            if stdin is not None:
                print(stdin)
            return "0"
        return self.read(cmd, cwd, stdin)


def seeds(text: str) -> list[int]:
    """Seeds from ``0-2`` or ``0,1,2``."""
    found: list[int] = []
    for part in text.split(","):
        low, dash, high = part.partition("-")
        if dash and int(high) < int(low):
            raise ValueError(f"{part} runs backward")
        found += range(int(low), int(high) + 1) if dash else [int(low)]
    if len(set(found)) < len(found):
        raise ValueError(f"a seed appears twice in {text}")
    return found


def git(*args: str) -> list[str]:
    """A git command."""
    return ["git", *args]


def check_clean(shell: Shell, repo: Path) -> None:
    """Refuse a working tree whose tracked files differ from the commit."""
    changed = shell.read(git("status", "--porcelain", "--untracked-files=no"), repo)
    if changed:
        raise Refused(
            "these files differ from the commit, and the jobs run the commit:\n"
            f"{changed}\nCommit them first"
        )


def publish(shell: Shell, repo: Path, sha: str) -> bool:
    """Push the commit and tag it, unless it is on ``main``.

    Returns
    -------
    bool
        Whether the commit is on ``main``.
    """
    shell.read(git("fetch", "-q", REMOTE, MAIN), repo)
    if shell.ok(git("merge-base", "--is-ancestor", sha, f"{REMOTE}/{MAIN}"), repo):
        return True
    branch = shell.read(git("branch", "--show-current"), repo)
    if branch in ("", MAIN):
        raise Refused(
            f"{sha[:7]} is not on {MAIN}, and is not on a branch of its own. "
            "Commit it on a branch"
        )
    shell.change(git("push", "-q", REMOTE, f"HEAD:refs/heads/{branch}"), repo)
    tag = f"refs/tags/run/{sha}"
    if not shell.read(git("ls-remote", REMOTE, tag), repo):
        shell.change(git("push", "-q", REMOTE, f"{sha}:{tag}"), repo)
    return False


def snapshot(shell: Shell, repo: Path) -> str:
    """Write a commit of the working tree on top of ``HEAD``, and return it.

    It reads the tree into an index of its own, so the branch and the index
    stay as they are. Untracked files go in, and ignored ones stay out.
    Writing objects changes nothing a dry run must keep, so it runs then too.
    """
    with tempfile.TemporaryDirectory() as tmp:
        index = f"GIT_INDEX_FILE={Path(tmp) / 'index'}"
        shell.read(["env", index, *git("read-tree", "HEAD")], repo)
        shell.read(["env", index, *git("add", "-A")], repo)
        tree = shell.read(["env", index, *git("write-tree")], repo)
    message = "scratch snapshot of the working tree"
    return shell.read(
        ["env", *SNAPSHOT_ENV, *git("commit-tree", tree, "-p", "HEAD", "-m", message)],
        repo,
    )


def publish_snapshot(shell: Shell, repo: Path, sha: str) -> None:
    """Push a snapshot to ``refs/scratch/<sha>``, unless it is there."""
    ref = f"{SCRATCH_REF}/{sha}"
    if not shell.read(git("ls-remote", REMOTE, ref), repo):
        shell.change(git("push", "-q", REMOTE, f"{sha}:{ref}"), repo)


def scratch_group(shell: Shell) -> None:
    """Make the pueue group ``scratch``, if pueue lacks it."""
    try:
        groups = json.loads(shell.read(["pueue", "group", "--json"]))
    except (subprocess.CalledProcessError, json.JSONDecodeError):
        groups = None
    if not isinstance(groups, dict) or SCRATCH_GROUP not in groups:
        shell.change(["pueue", "group", "add", SCRATCH_GROUP])


def checkout(shell: Shell, repo: Path, code: Path, sha: str) -> Path:
    """The checkout of the commit the jobs run from, made if missing."""
    folder = code / sha
    if not folder.exists():
        shell.change(git("worktree", "add", "-q", "--detach", str(folder), sha), repo)
    return folder


def results_clone(shell: Shell, results: Path) -> None:
    """Make the results clone, with ``runs/`` alone, if it is missing."""
    if (results / ".git").exists():
        return
    shell.change(
        git("clone", "-q", "--filter=blob:none", "--sparse", URL, str(results))
    )
    shell.change(git("-C", str(results), "sparse-checkout", "set", "runs"))


def uv(extra: Sequence[str] = ()) -> list[str]:
    """``uv run`` with the extras and the packages of ``$PROLEARN_WITH``."""
    cmd = ["uv", "run", "-q"]
    for name in EXTRAS:
        cmd += ["--extra", name]
    for package in filter(None, os.environ.get("PROLEARN_WITH", "").split(":")):
        cmd += ["--with", package]
    return [*cmd, *extra]


def kinds(shell: Shell, folder: Path, setting: str) -> tuple[dict[str, str], range]:
    """Each arm of the setting and the kind of model it runs, and the seeds the
    script runs."""
    try:
        out = shell.read(uv(["python", "-c", KINDS, setting]), folder)
    except subprocess.CalledProcessError as error:
        raise Refused(f"cannot read the arms of {setting}:\n{error.stderr}") from None
    read = json.loads(out.splitlines()[-1])
    return read["arms"], range(*read["seeds"])


def review_needed(results: Path, sha: str, on_main: bool) -> Path | None:
    """Where the commit's review goes, or None when it needs none: it is on
    ``main``, or an earlier review passed.

    Raises
    ------
    Refused
        If an earlier review failed.
    """
    if on_main:
        return None
    path = results / "runs" / "_reviews" / f"{sha}.md"
    if path.exists():
        text = path.read_text()
        if PASS in text:
            return None
        if FAIL in text:
            raise Refused(f"the review of {sha[:7]} failed. Read {path}")
    return path


def review(
    shell: Shell, folder: Path, results: Path, sha: str, on_main: bool
) -> str | None:
    """Queue the review of the commit, if it needs one.

    Returns
    -------
    str or None
        The pueue id of the review job, or None when no review is needed.
    """
    path = review_needed(results, sha, on_main)
    if path is None:
        return None
    cmd = [REVIEW, str(folder), f"{REMOTE}/{MAIN}", "--out", str(path)]
    label = f"review {sha[:7]}"
    return shell.change(
        ["pueue", "add", "-p", "-g", REVIEWS, "-l", label, "--", *cmd]
    ).strip()


def review_now(
    shell: Shell, folder: Path, results: Path, sha: str, on_main: bool
) -> bool:
    """Review the commit now, if it needs it, and wait for the verdict.

    Returns
    -------
    bool
        Whether a review ran.

    Raises
    ------
    Refused
        If the review fails, or writes no verdict.
    """
    path = review_needed(results, sha, on_main)
    if path is None:
        return False
    print(f"reviewing {sha[:7]} before submitting, which takes a few minutes")
    cmd = [REVIEW, str(folder), f"{REMOTE}/{MAIN}", "--out", str(path)]
    try:
        shell.change(cmd)
    except subprocess.CalledProcessError as error:
        if error.returncode == 2:
            raise Refused(f"the review of {sha[:7]} failed. Read {path}") from None
        raise Refused(f"the review of {sha[:7]} wrote no verdict") from None
    return True


def partition(args: argparse.Namespace) -> str:
    """The partitions of the array: ``--partition``, or by default the GPU
    partitions with ``--gpu`` and the CPU partition without."""
    if args.partition is not None:
        return args.partition
    return ",".join(GPU_PARTITIONS) if args.gpu else PARTITION


def submit_skipjack(
    shell: Shell,
    args: argparse.Namespace,
    sha: str,
    chosen: Sequence[int],
) -> list[str]:
    """Submit the sweep to Skipjack over the login's socket.

    Returns
    -------
    list of str
        The Slurm ids of the array, the pusher and the marker job, or of the
        array alone for a scratch sweep.
    """
    sweep = Sweep(
        setting=args.setting,
        sha=sha,
        tasks=[(arm, seed) for arm in args.arms for seed in chosen],
        cpus=args.cpus,
        time=args.time,
        gpus=args.gpus if args.gpu else 0,
        partition=partition(args),
        sync=sorted(
            {f"benchmarks/{GPU_ARMS[arm]}" for arm in args.arms if arm in GPU_ARMS}
        ),
        begin=args.at,
        after=[*filter(None, args.after.split(","))],
        hold=args.hold,
        last_only=args.last_only,
        issue=args.issue,
        scratch=args.scratch,
    )
    cmd = ["ssh", "-o", "BatchMode=yes", HOST, "bash", "-l", "-s"]
    bash = scratch_script(sweep) if args.scratch else script(sweep)
    try:
        out = shell.change(cmd, stdin=bash)
    except subprocess.CalledProcessError as error:
        raise Refused(f"the submission to {HOST} failed:\n{error.stderr}") from None
    return [] if shell.dry else job_ids(out)


def job(
    args: argparse.Namespace,
    folder: Path,
    results: Path,
    arm: str,
    seed: int,
    group: str,
    after: Sequence[str],
    checkpoints: Path,
    device: str | None = None,
) -> list[str]:
    """The ``pueue add`` command for one arm and seed.

    With ``--scratch``, ``results`` is the topic's folder, and the job writes
    nothing that is pushed.
    """
    device = device or ("auto" if group == "metal" else "cpu")
    if args.scratch:
        out = results / "out"
        place = [
            "--export", str(results), "--runs", str(checkpoints), "--replace",
            "--track-as", f"scratch/{args.scratch}/{args.setting}",
        ]  # fmt: skip
    else:
        # run_settings.py writes <setting>.json into this folder. It sits
        # beside the checkout, so the checkout stays clean.
        out = folder.with_name(f"{folder.name}-results")
        place = ["--export", str(results), "--push", "--runs", str(checkpoints)]
    run = uv([
        "python", "experiments/run_settings.py", args.setting, str(out),
        "--arms", arm, "--seeds", str(seed), "--device", device, *place,
        *(["--last-only"] if args.last_only else []),
    ])  # fmt: skip
    cmd = ["pueue", "add", "-p", "-g", group, "-w", str(folder)]
    label = f"{args.setting} · {arm} · seed{seed}"
    if args.issue:
        label = f"q{args.issue} · {label}"
    if args.scratch:
        label = f"scratch · {args.scratch} · {label}"
    cmd += ["-l", label]
    if after:
        cmd += ["--after", *after]
    if args.at:
        cmd += ["--delay", args.at]
    if args.hold:
        cmd += ["--stashed"]
    return [*cmd, "--", *run]


def reviewed(shell: Shell, results: Path, sha: str) -> bool:
    """Whether a commit is on ``main``, or its review in the clone passed."""
    review = results / "runs" / "_reviews" / f"{sha}.md"
    if review.exists() and PASS in review.read_text():
        return True
    return shell.ok(
        git("merge-base", "--is-ancestor", sha, f"{REMOTE}/{MAIN}"), results
    )


def why_not_shown(
    shell: Shell, results: Path, setting: str, arm: str, chosen: Sequence[int]
) -> list[str]:
    """What keeps an arm from being shown: each problem, or none.

    The figures draw every seed of a shown arm, so each seed already in the
    clone is checked, besides each of ``chosen``.
    """
    problems = []
    there = (results / "runs" / setting / arm).glob("seed*")
    found = {int(f.name.removeprefix("seed")) for f in there if f.name[4:].isdigit()}
    for seed in sorted(found | set(chosen)):
        folder = results / "runs" / setting / arm / f"seed{seed}"
        if not finished(folder):
            problems.append(f"seed {seed} has no finished run in {folder}")
            continue
        run_ = json.loads((folder / "run.json").read_text())["run"]
        # A pilot run with --last-only is scored at t = T alone, not a curve.
        if len(run_["checkpoints"]) < 2:
            problems.append(f"seed {seed} is a pilot, scored at one checkpoint")
            continue
        commit = run_["git"]
        if commit["dirty"]:
            problems.append(f"seed {seed} ran on code not committed")
        elif not reviewed(shell, results, commit["sha"]):
            problems.append(
                f"seed {seed} ran {commit['sha'][:7]}, which is not on {MAIN} "
                "and has no passed review"
            )
    return problems


def decide(
    shell: Shell,
    results: Path,
    setting: str,
    arms: Sequence[str],
    chosen: Sequence[int],
    drop: str | None,
) -> None:
    """Mark arms shown, or dropped with a reason, and push the status file.

    Raises
    ------
    Refused
        If an arm to show has a problem. Nothing is written.
    """
    if drop is None:
        shell.read(git("fetch", "-q", REMOTE, MAIN), results)
        problems = [
            f"{arm}: {problem}"
            for arm in arms
            for problem in why_not_shown(shell, results, setting, arm, chosen)
        ]
        if problems:
            raise Refused("cannot show these arms:\n" + "\n".join(problems))
    value = SHOWN if drop is None else f"{DROPPED}: {drop}"
    status = {**read_status(results, setting), **dict.fromkeys(arms, value)}
    if shell.dry:
        print(f"would mark {', '.join(arms)} {value}, and push")
        return
    try:
        write_status(results, setting, status)
    except ValueError as error:
        raise Refused(str(error)) from None
    push(results)
    print(f"{setting}: {', '.join(arms)} marked {value}")


def check_arms(
    shell: Shell,
    args: argparse.Namespace,
    folder: Path,
    repo: Path,
    chosen: Sequence[int],
) -> dict[str, str]:
    """Each arm of the setting and its kind of model, after checking that the
    setting has the arms, that a GPU sweep can use its GPUs, and that the
    script runs the seeds.

    Raises
    ------
    Refused
        If a check fails.
    """
    # A dry run made no checkout, so it reads the arms from the repo.
    known, allowed = kinds(shell, folder if folder.exists() else repo, args.setting)
    unknown = [arm for arm in args.arms if arm not in known]
    if unknown:
        raise Refused(f"arms not in {args.setting}: {', '.join(unknown)}")
    if args.gpu:
        idle = [arm for arm in args.arms if known[arm] not in GPU_KINDS]
        if idle:
            raise Refused(f"{', '.join(idle)} cannot use a GPU. Run them without --gpu")
    outside = [seed for seed in chosen if seed not in allowed]
    if outside:
        raise Refused(
            f"seeds {outside} are outside the script's "
            f"{allowed.start} to {allowed.stop - 1}"
        )
    return known


def run_scratch(
    shell: Shell,
    args: argparse.Namespace,
    repo: Path,
    code: Path,
    topic: Path,
    chosen: Sequence[int],
) -> int:
    """Snapshot the working tree, push it, and run it on the Mac or Skipjack,
    with no review and nothing written to ``runs/``.

    Raises
    ------
    Refused
        If the arms or seeds fail a check, or the submission fails.
    """
    sha = snapshot(shell, repo)
    folder = checkout(shell, repo, code, sha)
    known = check_arms(shell, args, folder, repo, chosen)
    if args.skipjack and not shell.ok(["ssh", "-O", "check", HOST]):
        raise Refused(f"no login to {HOST}. Run `ssh {HOST}` first")
    # Pushed only once every check passes, so a refused launch leaves no ref.
    publish_snapshot(shell, repo, sha)
    if args.skipjack:
        ids = submit_skipjack(shell, args, sha, chosen)
        if args.dry_run:
            print(f"scratch {args.scratch} {sha[:7]}: dry run, nothing submitted")
        else:
            print(f"scratch {args.scratch} {sha[:7]}: {HOST} array {ids[0]}")
        return 0
    scratch_group(shell)
    checkpoints = topic / "checkpoints" / sha
    after = [*filter(None, args.after.split(","))]
    ids = []
    for arm in args.arms:
        cpu = args.cpu or known[arm] != "Transformer"
        device = "cpu" if cpu else "auto"
        for seed in chosen:
            command = job(
                args, folder, topic, arm, seed, SCRATCH_GROUP, after, checkpoints,
                device,
            )  # fmt: skip
            ids.append(shell.change(command).strip())
    if args.dry_run:
        print(f"scratch {args.scratch} {sha[:7]}: dry run, {len(ids)} jobs not queued")
    else:
        print(f"scratch {args.scratch} {sha[:7]}: pueue jobs {', '.join(ids)}")
    return 0


def main(argv: Sequence[str] | None = None, shell: Shell | None = None) -> int:
    """Check the commit, review it, and queue one job per arm and seed."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("setting")
    parser.add_argument("arms", nargs="+")
    parser.add_argument(
        "--seeds", help="such as 0-4 or 0,3, by default 0-4, or 0 with --scratch"
    )
    parser.add_argument("--at", help="hold the jobs until this time")
    parser.add_argument(
        "--issue", type=int, help="the experiment's issue, for the jobs' labels"
    )
    parser.add_argument(
        "--after", default="", help="comma-separated pueue jobs to wait on"
    )
    parser.add_argument("--hold", action="store_true", help="leave the jobs stashed")
    parser.add_argument(
        "--cpu", action="store_true", help="run Transformers on the CPU too"
    )
    parser.add_argument(
        "--show", action="store_true", help="mark the arms shown, and run nothing"
    )
    parser.add_argument(
        "--drop", metavar="REASON", help="mark the arms dropped, and run nothing"
    )
    parser.add_argument(
        "--skipjack", action="store_true", help="run on Skipjack, through Slurm"
    )
    parser.add_argument(
        "--cpus", type=int, default=4, help="with --skipjack, CPUs per task"
    )
    parser.add_argument(
        "--time", default="12:00:00", help="with --skipjack, each task's time limit"
    )
    parser.add_argument(
        "--gpu", action="store_true", help="with --skipjack, one GPU per task"
    )
    parser.add_argument(
        "--gpus", type=int, default=1, help="with --gpu, GPUs per task"
    )
    parser.add_argument(
        "--partition",
        help=(
            "with --skipjack, the array's partitions, comma-separated, by "
            f"default {PARTITION}, or with --gpu {','.join(GPU_PARTITIONS)}"
        ),
    )
    parser.add_argument(
        "--last-only",
        action="store_true",
        help="score each run at the last checkpoint alone, as a pilot",
    )
    parser.add_argument(
        "--scratch",
        metavar="TOPIC",
        help="prototype: run the working tree, with no review, outside runs/",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.scratch is not None:
        if not TOPIC.fullmatch(args.scratch):
            parser.error("--scratch takes a topic of a-z, 0-9 and -, such as drift-lr")
        if args.show or args.drop is not None:
            parser.error("--scratch runs arms, and cannot show or drop them")
    if args.seeds is None:
        args.seeds = "0" if args.scratch else "0-4"
    if args.show and args.drop is not None:
        parser.error("--show and --drop exclude each other")
    if (args.gpu or args.partition is not None) and not args.skipjack:
        parser.error("--gpu and --partition need --skipjack")
    if (
        args.gpu
        and args.partition is not None
        and PARTITION in args.partition.split(",")
    ):
        parser.error(f"--gpu needs GPU partitions, and {PARTITION} has no GPUs")
    needs_gpu = [arm for arm in args.arms if arm in GPU_ARMS]
    if needs_gpu and not (args.show or args.drop is not None) and not args.gpu:
        parser.error(f"{', '.join(needs_gpu)} need --skipjack --gpu")
    shell = shell or Shell(dry=args.dry_run)
    try:
        chosen = seeds(args.seeds)
    except ValueError as error:
        parser.error(str(error))
    home = Path.home()
    code = Path(os.environ.get("PROLEARN_CODE") or home / "prolearn-code")
    results = Path(
        os.environ.get("PROLEARN_RESULTS") or home / "github" / "prolearn-results"
    )
    code, results = code.expanduser().resolve(), results.expanduser().resolve()
    # Checkpoints go outside every checkout, so a stopped job resumes after
    # its checkout is removed.
    checkpoints = Path(os.environ.get("PROLEARN_RUNS") or code / "checkpoints")
    checkpoints = checkpoints.expanduser().resolve()
    if args.show or args.drop is not None:
        try:
            decide(shell, results, args.setting, args.arms, chosen, args.drop)
        except Refused as error:
            print(f"run.py: {error}", file=sys.stderr)
            return 1
        return 0
    repo = Path(shell.read(git("rev-parse", "--show-toplevel")))
    if args.scratch:
        scratch = Path(os.environ.get("PROLEARN_SCRATCH") or code / "scratch")
        topic = scratch.expanduser().resolve() / args.scratch
        try:
            return run_scratch(shell, args, repo, code, topic, chosen)
        except Refused as error:
            print(f"run.py: {error}", file=sys.stderr)
            return 1
    try:
        check_clean(shell, repo)
        sha = shell.read(git("rev-parse", "HEAD"), repo)
        on_main = publish(shell, repo, sha)
        folder = checkout(shell, repo, code, sha)
        known = check_arms(shell, args, folder, repo, chosen)
        results_clone(shell, results)
        if args.skipjack:
            if not shell.ok(["ssh", "-O", "check", HOST]):
                raise Refused(f"no login to {HOST}. Run `ssh {HOST}` first")
            ran = review_now(shell, folder, results, sha, on_main)
            ids = submit_skipjack(shell, args, sha, chosen)
            if args.dry_run:
                print(f"{sha[:7]}: dry run, nothing submitted")
            else:
                where = "on main" if on_main else "reviewed" + (" now" if ran else "")
                array, pusher, marker = ids
                print(
                    f"{sha[:7]} ({where}): {HOST} array {array}, "
                    f"pusher {pusher}, marker {marker}"
                )
            return 0
        reviewed = review(shell, folder, results, sha, on_main)
    except Refused as error:
        print(f"run.py: {error}", file=sys.stderr)
        return 1
    after = [*filter(None, args.after.split(",")), *filter(None, [reviewed])]
    ids = []
    for arm in args.arms:
        cpu = args.cpu or known[arm] != "Transformer"
        group = "experiments" if cpu else "metal"
        for seed in chosen:
            command = job(args, folder, results, arm, seed, group, after, checkpoints)
            ids.append(shell.change(command).strip())
    if args.dry_run:
        print(f"{sha[:7]}: dry run, {len(ids)} jobs not queued")
        return 0
    where = "on main" if on_main else f"reviewed in pueue job {reviewed}"
    if not on_main and reviewed is None:
        where = "already reviewed"
    print(f"{sha[:7]} ({where}): pueue jobs {', '.join(ids)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
