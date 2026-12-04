"""Tests for the script that pushes run files from a results clone."""

from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import push_runs
import pytest
from push_runs import (
    LABEL,
    PREFIX,
    agent,
    main,
    push,
    push_batched,
    rebase,
    spawn,
)


@pytest.fixture(autouse=True)
def identity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give git a name and an address, and no user config, in every test."""
    for key in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{key}_NAME", "Test")
        monkeypatch.setenv(f"GIT_{key}_EMAIL", "test@example.com")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


def git(folder: Path, *args: str) -> str:
    """Run git in ``folder`` and return what it prints."""
    done = subprocess.run(
        ["git", "-C", str(folder), *args], check=True, capture_output=True, text=True
    )
    return done.stdout


@pytest.fixture
def remote(tmp_path: Path) -> Path:
    """A bare repository whose main holds one commit of code."""
    seed = tmp_path / "seed"
    seed.mkdir()
    git(seed, "init", "-q", "-b", "main")
    (seed / "README.md").write_text("code\n")
    git(seed, "add", "README.md")
    git(seed, "commit", "-q", "-m", "code")
    bare = tmp_path / "remote.git"
    git(tmp_path, "clone", "-q", "--bare", str(seed), str(bare))
    return bare


def clone(remote: Path, folder: Path) -> Path:
    """A clone of ``remote`` in ``folder``."""
    git(folder.parent, "clone", "-q", str(remote), str(folder))
    return folder


def write(folder: Path, name: str) -> None:
    """Write one run file under ``runs/``."""
    path = folder / "runs" / "s" / "arm" / "seed0" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{}\n")


@pytest.mark.slow
def test_new_files_are_committed_and_pushed(remote: Path, tmp_path: Path) -> None:
    """The new files reach main in one commit whose message says how many."""
    mac = clone(remote, tmp_path / "mac")
    write(mac, "run.json")
    write(mac, "step-00000000.json")
    assert push(mac) == 2
    log = git(remote, "log", "-1", "--format=%s", "main")
    assert log.startswith(f"{PREFIX} 2 files from ")
    files = git(remote, "ls-tree", "-r", "--name-only", "main").split()
    assert "runs/s/arm/seed0/run.json" in files


@pytest.mark.slow
def test_nothing_new_pushes_nothing(remote: Path, tmp_path: Path) -> None:
    """With no new files, no commit is made."""
    mac = clone(remote, tmp_path / "mac")
    before = git(remote, "rev-parse", "main")
    assert push(mac) == 0
    assert git(remote, "rev-parse", "main") == before


@pytest.mark.slow
def test_a_push_behind_another_rebases_onto_it(remote: Path, tmp_path: Path) -> None:
    """When the other machine pushed first, the push rebases and keeps both."""
    mac, cluster = clone(remote, tmp_path / "mac"), clone(remote, tmp_path / "hpc")
    write(cluster, "step-00000010.json")
    push(cluster)
    write(mac, "step-00000020.json")
    push(mac)
    files = git(remote, "ls-tree", "-r", "--name-only", "main").split()
    assert "runs/s/arm/seed0/step-00000010.json" in files
    assert "runs/s/arm/seed0/step-00000020.json" in files


@pytest.mark.slow
def test_a_push_behind_another_never_removes_a_running_seeds_folder(
    remote: Path, tmp_path: Path
) -> None:
    """A task keeps writing into its seed's folder while the pusher catches up
    with main, so the folder stays at every step of the push. A rebase checked
    out main first, which removed the folder of a seed whose files only the
    local commit held, and the task's next write failed."""
    mac, cluster = clone(remote, tmp_path / "mac"), clone(remote, tmp_path / "hpc")
    write(mac, "step-00000010.json")
    push(mac)
    seed = cluster / "runs" / "s" / "arm" / "seed1"
    seed.mkdir(parents=True)
    (seed / "run.json").write_text("{}\n")
    # Git runs this hook at each change of a ref, such as each move of HEAD.
    log = tmp_path / "missing.log"
    hook = cluster / ".git" / "hooks" / "reference-transaction"
    hook.write_text(
        "#!/bin/sh\n"
        f'[ "$1" = committed ] && [ ! -d "{seed}" ] && echo "$1" >> "{log}"\n'
        "exit 0\n"
    )
    hook.chmod(0o755)
    assert push(cluster) == 1
    assert not log.exists()
    files = git(remote, "ls-tree", "-r", "--name-only", "main").split()
    assert "runs/s/arm/seed0/step-00000010.json" in files
    assert "runs/s/arm/seed1/run.json" in files
    assert (cluster / "runs" / "s" / "arm" / "seed0" / "step-00000010.json").exists()


@pytest.mark.slow
def test_a_commit_left_by_a_failed_push_is_pushed_later(
    remote: Path, tmp_path: Path
) -> None:
    """A commit that did not reach the remote goes out with the next push."""
    mac = clone(remote, tmp_path / "mac")
    write(mac, "run.json")
    with pytest.raises(subprocess.CalledProcessError):
        push(mac, branch="missing", attempts=1)
    assert push(mac) == 0
    files = git(remote, "ls-tree", "-r", "--name-only", "main").split()
    assert "runs/s/arm/seed0/run.json" in files


@pytest.mark.slow
def test_a_clone_with_nothing_new_catches_up(remote: Path, tmp_path: Path) -> None:
    """With nothing to push, the clone still moves to the remote's main."""
    mac, cluster = clone(remote, tmp_path / "mac"), clone(remote, tmp_path / "hpc")
    write(mac, "step-00000010.json")
    push(mac)
    assert push(cluster) == 0
    assert git(cluster, "rev-parse", "HEAD") == git(remote, "rev-parse", "main")
    assert (cluster / "runs" / "s" / "arm" / "seed0" / "step-00000010.json").exists()


@pytest.mark.slow
def test_a_failed_rebase_is_aborted(remote: Path, tmp_path: Path) -> None:
    """A rebase that stops on a clash is aborted, so none is left in progress
    and the clone keeps its commit."""
    mac, cluster = clone(remote, tmp_path / "mac"), clone(remote, tmp_path / "hpc")
    write(mac, "run.json")
    push(mac)
    write(cluster, "run.json")
    (cluster / "runs" / "s" / "arm" / "seed0" / "run.json").write_text("[]\n")
    git(cluster, "add", "-A")
    git(cluster, "commit", "-q", "-m", f"{PREFIX} 1 files from hpc")
    head = git(cluster, "rev-parse", "HEAD")
    git(cluster, "fetch", "-q", "origin", "main")
    with pytest.raises(subprocess.CalledProcessError):
        rebase(cluster, "origin/main")
    state = Path(git(cluster, "rev-parse", "--absolute-git-dir").strip())
    assert not (state / "rebase-merge").exists()
    assert not (state / "rebase-apply").exists()
    assert git(cluster, "rev-parse", "HEAD") == head


@pytest.mark.slow
def test_a_task_write_that_clashes_with_main_keeps_the_tasks_version(
    remote: Path, tmp_path: Path
) -> None:
    """When the autostash of a task's newer file clashes with main's, the
    task's file stays, with no unmerged files and no stash left, and the next
    push sends it."""
    mac, cluster = clone(remote, tmp_path / "mac"), clone(remote, tmp_path / "hpc")
    write(cluster, "run.json")
    push(cluster)
    git(mac, "pull", "-q")
    (mac / "runs" / "s" / "arm" / "seed0" / "run.json").write_text('{"mac": 1}\n')
    push(mac)
    # A task rewrites the file after the pusher's commit, before its rebase.
    path = cluster / "runs" / "s" / "arm" / "seed0" / "run.json"
    path.write_text('{"task": 2}\n')
    before = path.stat()
    git(cluster, "fetch", "-q", "origin", "main")
    rebase(cluster, "origin/main")
    # The move never writes the task's file, so a write it makes meanwhile
    # is never lost.
    after = path.stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    assert git(cluster, "diff", "--name-only", "--diff-filter=U") == ""
    assert git(cluster, "stash", "list") == ""
    assert path.read_text() == '{"task": 2}\n'
    assert push(cluster) == 1
    assert git(remote, "show", "main:runs/s/arm/seed0/run.json") == '{"task": 2}\n'


@pytest.mark.slow
def test_a_new_task_file_that_main_also_added_keeps_the_tasks_version(
    remote: Path, tmp_path: Path
) -> None:
    """A file the task wrote but the pusher has not committed yet stays as
    the task wrote it when main adds the same file, and the next push sends
    it."""
    mac, cluster = clone(remote, tmp_path / "mac"), clone(remote, tmp_path / "hpc")
    write(mac, "run.json")
    push(mac)
    path = cluster / "runs" / "s" / "arm" / "seed0" / "run.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"task": 2}\n')
    git(cluster, "fetch", "-q", "origin", "main")
    rebase(cluster, "origin/main")
    assert path.read_text() == '{"task": 2}\n'
    assert git(cluster, "rev-parse", "HEAD") == git(remote, "rev-parse", "main")
    assert push(cluster) == 1
    assert git(remote, "show", "main:runs/s/arm/seed0/run.json") == '{"task": 2}\n'


@pytest.mark.slow
def test_files_outside_runs_and_temporary_files_stay_out(
    remote: Path, tmp_path: Path
) -> None:
    """Only runs/ is committed, even with other files staged, and a file
    still being written is left out."""
    mac = clone(remote, tmp_path / "mac")
    (mac / ".git" / "info" / "exclude").write_text("runs/**/.*.tmp\n")
    (mac / "notes.txt").write_text("private\n")
    git(mac, "add", "notes.txt")
    write(mac, ".step-00000000.json.abc.tmp")
    write(mac, "run.json")
    assert push(mac) == 1
    files = git(remote, "ls-tree", "-r", "--name-only", "main").split()
    assert "notes.txt" not in files
    assert "runs/s/arm/seed0/run.json" in files
    assert not any(name.endswith(".tmp") for name in files)
    assert "notes.txt" in git(mac, "diff", "--cached", "--name-only")


@pytest.mark.slow
def test_a_commit_that_is_not_run_files_is_never_pushed(
    remote: Path, tmp_path: Path
) -> None:
    """A code commit left in the clone stops the push, and nothing reaches
    the remote, run files included."""
    mac = clone(remote, tmp_path / "mac")
    (mac / "README.md").write_text("changed\n")
    git(mac, "commit", "-qam", "Change the code")
    write(mac, "run.json")
    before = git(remote, "rev-parse", "main")
    with pytest.raises(ValueError, match="not a commit of run files"):
        push(mac)
    assert git(remote, "rev-parse", "main") == before


@pytest.mark.slow
def test_a_commit_of_run_files_under_another_message_is_never_pushed(
    remote: Path, tmp_path: Path
) -> None:
    """Only the pusher's own commits go out, named by their message."""
    mac = clone(remote, tmp_path / "mac")
    write(mac, "run.json")
    git(mac, "add", "runs")
    git(mac, "commit", "-qm", "By hand")
    with pytest.raises(ValueError, match="not a commit of run files"):
        push(mac)


def test_the_agent_runs_this_script_on_the_clone(tmp_path: Path) -> None:
    """The launchd agent names this script, the clone and the interval."""
    plist = agent(tmp_path / "clone & co", interval=30)
    assert f"<string>{LABEL}</string>" in plist
    assert "push_runs.py</string>" in plist
    assert "clone &amp; co</string>" in plist
    assert "<integer>30</integer>" in plist


def test_until_needs_every(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """--until alone is refused."""
    argv = ["push_runs.py", str(tmp_path), "--until", str(tmp_path / "done")]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        main()


@pytest.mark.slow
def test_every_stops_after_the_push_that_follows_the_marker(
    remote: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the marker already there, the loop pushes once and stops."""
    mac = clone(remote, tmp_path / "mac")
    write(mac, "run.json")
    marker = tmp_path / "done"
    marker.touch()
    argv = ["push_runs.py", str(mac), "--every", "0", "--until", str(marker)]
    monkeypatch.setattr(sys, "argv", argv)
    main()
    files = git(remote, "ls-tree", "-r", "--name-only", "main").split()
    assert "runs/s/arm/seed0/run.json" in files


@pytest.mark.slow
def test_a_batched_push_pushes_what_was_written_while_it_waited(
    remote: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file written while a push waits goes out in that push's one commit,
    and a push started meanwhile leaves its files to the waiting one."""
    mac = clone(remote, tmp_path / "mac")
    write(mac, "run.json")
    waits, go = threading.Event(), threading.Event()

    def wait(seconds: float) -> None:
        waits.set()
        assert go.wait(timeout=60)

    monkeypatch.setattr(push_runs, "time", SimpleNamespace(sleep=wait))
    done: list[int] = []
    first = threading.Thread(target=lambda: done.append(push_batched(mac, 1.0)))
    first.start()
    assert waits.wait(timeout=60)
    write(mac, "step-00000000.json")
    assert push_batched(mac, 1.0) == 0
    go.set()
    first.join(timeout=60)
    assert done == [2]
    log = git(remote, "log", "-2", "--format=%s", "main").splitlines()
    assert log[0].startswith(f"{PREFIX} 2 files from ")
    assert not log[1].startswith(PREFIX)


def test_batch_and_every_do_not_go_together(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """--batch with --every is refused."""
    argv = ["push_runs.py", str(tmp_path), "--batch", "1", "--every", "10"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        main()


@pytest.mark.slow
def test_a_spawned_push_runs_on_its_own_and_pushes(
    remote: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The spawned push runs in its own session and reaches main."""
    monkeypatch.setattr(push_runs, "LOGS", tmp_path / "logs")
    mac = clone(remote, tmp_path / "mac")
    write(mac, "run.json")
    process = spawn(mac, batch=0)
    assert process.wait(timeout=60) == 0
    files = git(remote, "ls-tree", "-r", "--name-only", "main").split()
    assert "runs/s/arm/seed0/run.json" in files


def test_a_spawned_push_outlives_the_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The push starts in a session of its own, with no input, batched."""
    monkeypatch.setattr(push_runs, "LOGS", tmp_path / "logs")
    started: list[tuple[list[str], dict[str, object]]] = []

    def popen(argv: list[str], **kwargs: object) -> None:
        started.append((argv, kwargs))

    monkeypatch.setattr(subprocess, "Popen", popen)
    spawn(tmp_path / "clone", batch=1.5)
    ((argv, kwargs),) = started
    assert argv[-3:] == [str(tmp_path / "clone"), "--batch", "1.5"]
    assert kwargs["start_new_session"] is True
    assert kwargs["stdin"] is subprocess.DEVNULL
