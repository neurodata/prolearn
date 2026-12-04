"""Commit the new run files in a results clone, and push them.

A results clone is a clone of this repository that the run scripts write
into, with ``run_settings.py --export <clone>``. This script commits what is
new under its ``runs/`` and pushes it. If another machine pushed first, it
rebases onto that push and tries again. Each run's files are its own, so a
rebase never meets a conflict. One pusher runs per machine, so pushes from
the jobs never race each other.

    uv run python experiments/push_runs.py ~/github/prolearn-results

``--every`` repeats it, as a job beside a Slurm array does, until a file
named by ``--until`` exists. On the Mac, ``--agent`` prints a launchd agent
that runs it once a minute instead:

    uv run python experiments/push_runs.py ~/github/prolearn-results --agent \\
        > ~/Library/LaunchAgents/local.prolearn-push-runs.plist
    launchctl bootstrap gui/$(id -u) \\
        ~/Library/LaunchAgents/local.prolearn-push-runs.plist

A results clone needs only ``runs/``:

    git clone --filter=blob:none --sparse \\
        git@github.com:neurodata/prolearn.git ~/github/prolearn-results
    git -C ~/github/prolearn-results sparse-checkout set runs
"""

from __future__ import annotations

import argparse
import fcntl
import socket
import subprocess
import sys
import time
from pathlib import Path
from xml.sax.saxutils import escape

LOCK_NAME = "push-runs.lock"
"""Held in the clone's git folder while a push runs."""

PREFIX = "runs:"
"""How each commit's message starts, so a log can leave them out."""

LABEL = "local.prolearn-push-runs"
"""The launchd agent's label."""


def git(clone: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run git in ``clone``, and raise if it fails."""
    return subprocess.run(
        ["git", "-C", str(clone), *args], check=True, capture_output=True, text=True
    )


def commit(clone: Path) -> int:
    """Commit what is new under ``runs/``, and return how many files changed.

    Only ``runs/`` goes into the commit, whatever else is staged.
    """
    if not (clone / "runs").exists():
        return 0
    git(clone, "add", "-A", "--", "runs")
    names = git(clone, "diff", "--cached", "--name-only", "--", "runs").stdout.split()
    if names:
        host = socket.gethostname().split(".")[0]
        message = f"{PREFIX} {len(names)} files from {host}"
        git(clone, "commit", "-q", "-m", message, "--", "runs")
    return len(names)


def check_ahead(clone: Path, remote: str, branch: str) -> None:
    """Refuse to push a commit that is not a commit of run files.

    Raises
    ------
    ValueError
        If a commit the remote lacks touches anything outside ``runs/``, or
        does not start its message with `PREFIX`.
    """
    for line in git(
        clone, "log", "--format=%H %s", f"{remote}/{branch}..HEAD"
    ).stdout.splitlines():
        sha, _, subject = line.partition(" ")
        touched = git(
            clone, "diff-tree", "--no-commit-id", "--name-only", "-r", sha
        ).stdout.split()
        outside = [name for name in touched if not name.startswith("runs/")]
        if outside or not subject.startswith(PREFIX):
            where = f": it touches {', '.join(outside)}" if outside else ""
            raise ValueError(
                f"{clone} holds commit {sha[:7]}, {subject!r}, which is not a "
                f"commit of run files{where}. Move it out of the results "
                "clone, then push again"
            )


def ahead(clone: Path, remote: str, branch: str) -> int:
    """How many commits the clone holds that ``remote``'s ``branch`` lacks."""
    counted = git(clone, "rev-list", "--count", f"{remote}/{branch}..HEAD")
    return int(counted.stdout)


def rebase(clone: Path, onto: str) -> None:
    """Rebase the clone onto ``onto``, and leave no conflict behind.

    The rebase runs even when the clone has nothing to push, so the clone
    keeps up with the remote. A rebase that stops, such as on a run file
    that both sides changed, would otherwise stay in progress and fail every
    later push. It is aborted, which leaves the clone as it was.

    A run can rewrite a file between the commit and the rebase. The rebase
    stashes that write and applies it again at the end. When ``onto``
    changed the same file, that apply clashes after the rebase is done, so
    there is nothing to abort. The run's write is newer, so it is kept, and
    the stash that git keeps for it is dropped.
    """
    try:
        git(clone, "rebase", "-q", "--autostash", onto)
    except subprocess.CalledProcessError:
        if not _keep_local_writes(clone):
            subprocess.run(
                ["git", "-C", str(clone), "rebase", "--abort"], capture_output=True
            )
            raise
    else:
        _keep_local_writes(clone)


def _keep_local_writes(clone: Path) -> bool:
    """Settle files an autostash left unmerged in favor of the local write.

    Returns whether there were any. A rebase still in progress is left to
    the caller to abort, since its unmerged files are commits, not the
    autostash.
    """
    state = Path(git(clone, "rev-parse", "--absolute-git-dir").stdout.strip())
    if (state / "rebase-merge").exists() or (state / "rebase-apply").exists():
        return False
    unmerged = git(clone, "diff", "--name-only", "--diff-filter=U").stdout.split()
    if not unmerged:
        return False
    # In the autostash's apply, "theirs" is the stashed local write.
    git(clone, "checkout", "--theirs", "--", *unmerged)
    git(clone, "reset", "-q", "--", *unmerged)
    if git(clone, "stash", "list").stdout.strip():
        git(clone, "stash", "drop", "-q")
    return True


def push(
    clone: Path,
    remote: str = "origin",
    branch: str = "main",
    attempts: int = 5,
    wait: float = 2.0,
) -> int:
    """Commit the new run files, rebase onto the remote, and push them.

    Parameters
    ----------
    clone : Path
        The results clone.
    remote, branch : str
        Where to push.
    attempts : int, default=5
        How many times to try the rebase and the push.
    wait : float, default=2.0
        Seconds before the second attempt, doubled before each later one.

    Returns
    -------
    int
        How many files the new commit changed, 0 when nothing was new.

    Raises
    ------
    subprocess.CalledProcessError
        If the last attempt fails.
    ValueError
        If the clone holds a commit the remote lacks that is not a commit of
        run files. Nothing is pushed.
    """
    folder = Path(git(clone, "rev-parse", "--absolute-git-dir").stdout.strip())
    with open(folder / LOCK_NAME, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        changed = commit(clone)
        for attempt in range(attempts):
            try:
                git(clone, "fetch", "-q", remote, branch)
                mine = ahead(clone, remote, branch)
                if mine:
                    check_ahead(clone, remote, branch)
                rebase(clone, f"{remote}/{branch}")
                if mine:
                    git(clone, "push", "-q", remote, f"HEAD:{branch}")
                return changed
            except subprocess.CalledProcessError:
                if attempt == attempts - 1:
                    raise
                time.sleep(wait * 2**attempt)
    return changed  # pragma: no cover, the loop returns or raises


def agent(clone: Path, interval: int = 60) -> str:
    """A launchd agent that runs this script on ``clone`` every ``interval`` s."""
    arguments = [sys.executable, str(Path(__file__).resolve()), str(clone.resolve())]
    strings = "\n".join(f"    <string>{escape(a)}</string>" for a in arguments)
    logs = Path.home() / ".local" / "state" / "prolearn-push-runs"
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" \
"http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>{LABEL}</string>
  <key>ProgramArguments</key>
  <array>
{strings}
  </array>
  <key>StartInterval</key>
  <integer>{interval}</integer>
  <key>StandardOutPath</key>
  <string>{escape(str(logs / "push.log"))}</string>
  <key>StandardErrorPath</key>
  <string>{escape(str(logs / "push.err"))}</string>
</dict>
</plist>
"""


def main() -> None:
    """Push once, repeat with ``--every``, or print the launchd agent."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("clone", type=Path, help="the results clone")
    parser.add_argument("--remote", default="origin")
    parser.add_argument("--branch", default="main")
    parser.add_argument(
        "--every", type=float, help="push again every this many seconds"
    )
    parser.add_argument(
        "--until",
        type=Path,
        help="with --every, stop after the push that follows this file appearing",
    )
    parser.add_argument(
        "--agent", action="store_true", help="print a launchd agent and exit"
    )
    args = parser.parse_args()
    if args.agent:
        print(agent(args.clone), end="")
        return
    if args.until is not None and args.every is None:
        parser.error("--until needs --every")
    while True:
        last = args.until is not None and args.until.exists()
        changed = push(args.clone, args.remote, args.branch)
        if changed:
            print(f"pushed {changed} files", flush=True)
        if args.every is None or last:
            return
        time.sleep(args.every)


if __name__ == "__main__":
    main()
