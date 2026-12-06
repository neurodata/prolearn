"""Tests for the command that queues runs of arms as pueue jobs."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest
import run as launcher

SHA = "a" * 40
SNAP = "c" * 40
KINDS = {"batch-mlp": "MLP", "batch-transformer": "Transformer", "batch-qwen": "LLM"}


@dataclass
class FakeShell(launcher.Shell):
    """A shell that answers from its fields, and runs nothing."""

    repo: Path = Path("/repo")
    status: str = ""
    on_main: bool = True
    branch: str = "topic"
    tag: str = ""
    socket: bool = True
    review_exit: int = 0
    stdin: str | None = None

    def read(
        self, cmd: Sequence[str], cwd: Path | None = None, stdin: str | None = None
    ) -> str:
        """Answer a command that changes nothing."""
        cmd = list(cmd)
        if cmd[:2] == ["git", "rev-parse"]:
            return str(self.repo) if "--show-toplevel" in cmd else SHA
        if cmd[:2] == ["git", "status"]:
            return self.status
        if cmd[:2] == ["git", "branch"]:
            return self.branch
        if cmd[:2] == ["git", "ls-remote"]:
            return self.tag
        if cmd[:2] == ["git", "fetch"]:
            return ""
        if cmd[0] == "env":
            return SNAP if "commit-tree" in cmd else "tree"
        if cmd[0] == "uv":
            return "noise\n" + json.dumps({"arms": KINDS, "seeds": [0, 5]})
        return str(len(self.log))

    def ok(self, cmd: Sequence[str], cwd: Path | None = None) -> bool:
        """Whether the login socket is up, or the commit is on main."""
        if list(cmd[:2]) == ["ssh", "-O"]:
            return self.socket
        return self.on_main

    def change(
        self, cmd: Sequence[str], cwd: Path | None = None, stdin: str | None = None
    ) -> str:
        """Log a command that changes something, and give it a pueue id, or
        answer as the reviewer or the cluster would."""
        self.log.append(list(cmd))
        if cmd[0] == launcher.REVIEW and self.review_exit:
            raise subprocess.CalledProcessError(self.review_exit, list(cmd))
        if cmd[0] == "ssh":
            self.stdin = stdin
            return "Submitted\njobs: 101 102 103"
        return str(len(self.log) - 1)


@pytest.fixture(autouse=True)
def places(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the code checkouts and the results clone into ``tmp_path``."""
    monkeypatch.setenv("PROLEARN_CODE", str(tmp_path / "code"))
    monkeypatch.setenv("PROLEARN_RESULTS", str(tmp_path / "results"))
    monkeypatch.delenv("PROLEARN_WITH", raising=False)
    monkeypatch.delenv("PROLEARN_RUNS", raising=False)
    (tmp_path / "results" / ".git").mkdir(parents=True)
    return tmp_path


def jobs(shell: FakeShell) -> list[list[str]]:
    """The pueue jobs of runs that the shell queued."""
    return [cmd for cmd in shell.log if cmd[:2] == ["pueue", "add"] and "-w" in cmd]


def option(cmd: list[str], flag: str) -> str:
    """The value after ``flag`` in ``cmd``."""
    return cmd[cmd.index(flag) + 1]


def test_seeds_read_ranges_and_lists() -> None:
    """Seeds come as a range, a list, or both."""
    assert launcher.seeds("0-2") == [0, 1, 2]
    assert launcher.seeds("0,3,5-6") == [0, 3, 5, 6]
    with pytest.raises(ValueError, match="twice"):
        launcher.seeds("0-2,1")
    with pytest.raises(ValueError, match="backward"):
        launcher.seeds("2-0")


def test_seeds_outside_the_scripts_refuse(capsys: pytest.CaptureFixture[str]) -> None:
    """A seed the run script does not run stops the launch."""
    shell = FakeShell()
    assert launcher.main(["linear", "batch-mlp", "--seeds", "5"], shell) == 1
    assert not jobs(shell)
    assert "outside" in capsys.readouterr().err


def test_the_issue_and_checkpoints_reach_each_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--issue starts each label, and $PROLEARN_RUNS holds the checkpoints."""
    monkeypatch.setenv("PROLEARN_RUNS", str(tmp_path / "ckpt"))
    shell = FakeShell()
    launcher.main(["linear", "batch-mlp", "--seeds", "0", "--issue", "159"], shell)
    (job,) = jobs(shell)
    assert option(job, "-l") == "q159 · linear · batch-mlp · seed0"
    assert option(job, "--runs") == str(tmp_path / "ckpt")


def test_a_commit_on_main_runs_at_once(places: Path) -> None:
    """On main, nothing is pushed or reviewed, and each arm and seed is a job
    in the group of its kind of model."""
    shell = FakeShell()
    argv = ["linear", "batch-mlp", "batch-transformer", "--seeds", "0-1"]
    assert launcher.main(argv, shell) == 0
    assert not [cmd for cmd in shell.log if "push" in cmd]
    assert not [cmd for cmd in shell.log if "reviews" in cmd]
    queued = jobs(shell)
    assert len(queued) == 4
    groups = [option(cmd, "-g") for cmd in queued]
    assert groups == ["experiments"] * 2 + ["metal"] * 2
    first = queued[0]
    assert option(first, "-w") == str(places / "code" / SHA)
    assert option(first, "-l") == "linear · batch-mlp · seed0"
    assert option(first, "--device") == "cpu"
    assert option(queued[2], "--device") == "auto"
    assert option(first, "--export") == str(places / "results")
    assert "--push" in first
    assert option(first, "--runs") == str(places / "code" / "checkpoints")
    assert "--after" not in first
    out = Path(first[first.index("experiments/run_settings.py") + 2])
    assert out == places / "code" / f"{SHA}-results"


def test_the_checkout_is_made_once(places: Path) -> None:
    """A checkout of the commit is made when missing, and reused after."""
    shell = FakeShell()
    launcher.main(["linear", "batch-mlp"], shell)
    assert shell.log[0][1:3] == ["worktree", "add"]
    (places / "code" / SHA).mkdir(parents=True)
    again = FakeShell()
    launcher.main(["linear", "batch-mlp"], again)
    assert not [cmd for cmd in again.log if "worktree" in cmd]


def test_a_commit_off_main_is_pushed_tagged_and_reviewed(places: Path) -> None:
    """Off main, the branch and a tag are pushed, the review is queued, and the
    jobs wait on it."""
    shell = FakeShell(on_main=False)
    assert launcher.main(["linear", "batch-mlp", "--seeds", "0"], shell) == 0
    pushes = [cmd[-1] for cmd in shell.log if cmd[:2] == ["git", "push"]]
    assert pushes == ["HEAD:refs/heads/topic", f"{SHA}:refs/tags/run/{SHA}"]
    review = next(cmd for cmd in shell.log if "reviews" in cmd)
    assert review[review.index("--") + 1] == launcher.REVIEW
    path = places / "results" / "runs" / "_reviews" / f"{SHA}.md"
    assert option(review, "--out") == str(path)
    (job,) = jobs(shell)
    assert option(job, "--after") == str(shell.log.index(review))


def test_a_tag_already_pushed_is_not_pushed_again() -> None:
    """A second launch of the same commit pushes only the branch."""
    shell = FakeShell(on_main=False, tag=f"{SHA}\trefs/tags/run/{SHA}")
    launcher.main(["linear", "batch-mlp"], shell)
    pushes = [cmd[-1] for cmd in shell.log if cmd[:2] == ["git", "push"]]
    assert pushes == ["HEAD:refs/heads/topic"]


def test_a_passed_review_is_not_run_again(places: Path) -> None:
    """With a review that passed, the jobs start without another."""
    path = places / "results" / "runs" / "_reviews" / f"{SHA}.md"
    path.parent.mkdir(parents=True)
    path.write_text(f"# Review\n\n{launcher.PASS}\n")
    shell = FakeShell(on_main=False)
    assert launcher.main(["linear", "batch-mlp"], shell) == 0
    assert not [cmd for cmd in shell.log if "reviews" in cmd]
    assert all("--after" not in job for job in jobs(shell))


def test_a_failed_review_refuses(
    places: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """With a review that failed, nothing is queued."""
    path = places / "results" / "runs" / "_reviews" / f"{SHA}.md"
    path.parent.mkdir(parents=True)
    path.write_text(f"# Review\n\n{launcher.FAIL}\n")
    shell = FakeShell(on_main=False)
    assert launcher.main(["linear", "batch-mlp"], shell) == 1
    assert not jobs(shell)
    assert "failed" in capsys.readouterr().err


@pytest.mark.parametrize("branch", ["", "main"])
def test_a_commit_off_main_without_a_branch_refuses(branch: str) -> None:
    """A detached commit, or one on a local main ahead of origin, is refused."""
    shell = FakeShell(on_main=False, branch=branch)
    assert launcher.main(["linear", "batch-mlp"], shell) == 1
    assert not shell.log


def test_changes_not_committed_refuse(capsys: pytest.CaptureFixture[str]) -> None:
    """A changed tracked file stops the launch before anything happens."""
    shell = FakeShell(status=" M src/prolearn/x.py")
    assert launcher.main(["linear", "batch-mlp"], shell) == 1
    assert not shell.log
    assert "Commit them first" in capsys.readouterr().err


def test_an_unknown_arm_refuses(capsys: pytest.CaptureFixture[str]) -> None:
    """An arm the setting lacks stops the launch, and no job is queued."""
    shell = FakeShell()
    assert launcher.main(["linear", "batch-gru"], shell) == 1
    assert not jobs(shell)
    assert "batch-gru" in capsys.readouterr().err


def test_scheduling_options_reach_every_job() -> None:
    """--at, --after, --hold and --cpu shape each job."""
    shell = FakeShell(on_main=False)
    argv = ["linear", "batch-transformer", "--seeds", "0,1"]
    argv += ["--at", "2026-12-04T02:00:00-05:00", "--after", "7,8"]
    argv += ["--hold", "--cpu"]
    launcher.main(argv, shell)
    review = next(i for i, cmd in enumerate(shell.log) if "reviews" in cmd)
    for job in jobs(shell):
        assert option(job, "-g") == "experiments"
        assert option(job, "--device") == "cpu"
        assert option(job, "--delay") == "2026-12-04T02:00:00-05:00"
        start = job.index("--after") + 1
        assert job[start : start + 3] == ["7", "8", str(review)]
        assert "--stashed" in job


def test_prolearn_with_adds_packages(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each package in $PROLEARN_WITH joins each job's environment."""
    monkeypatch.setenv("PROLEARN_WITH", "/a/tracker:rich")
    shell = FakeShell()
    launcher.main(["linear", "batch-mlp", "--seeds", "0"], shell)
    (job,) = jobs(shell)
    run = job[job.index("--") + 1 :]
    assert run[run.index("/a/tracker") - 1] == "--with"
    assert run[run.index("rich") - 1] == "--with"


def test_a_missing_results_clone_is_made(places: Path) -> None:
    """Without a results clone, a sparse clone of runs/ is made first."""
    (places / "results" / ".git").rmdir()
    shell = FakeShell()
    launcher.main(["linear", "batch-mlp", "--seeds", "0"], shell)
    clones = [cmd for cmd in shell.log if "clone" in cmd or "sparse-checkout" in cmd]
    assert clones[0][:2] == ["git", "clone"]
    assert clones[1][-2:] == ["set", "runs"]


def test_a_dry_run_changes_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The real shell, dry, prints the commands that change things."""
    ran: list[list[str]] = []
    shell = launcher.Shell(dry=True)

    def read(cmd: Sequence[str], cwd: Path | None = None) -> str:
        ran.append(list(cmd))
        return ""

    monkeypatch.setattr(shell, "read", read)
    assert shell.change(["pueue", "add", "--", "x"]) == "0"
    assert not ran
    assert "would run: pueue add -- x" in capsys.readouterr().out


def finished_run(
    results: Path,
    arm: str,
    seed: int,
    sha: str,
    dirty: bool,
    checkpoints: Sequence[int] = (0, 50),
) -> None:
    """Write a finished run of ``arm`` into the results clone."""
    folder = results / "runs" / "linear" / arm / f"seed{seed}"
    folder.mkdir(parents=True)
    run_ = {"checkpoints": list(checkpoints), "git": {"sha": sha, "dirty": dirty}}
    (folder / "run.json").write_text(json.dumps({"run": run_}))
    for t in checkpoints:
        (folder / f"step-{t:08d}.json").write_text("{}")


@pytest.fixture
def pushed(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Record the pushes of the results clone, in place of making them."""
    calls: list[Path] = []
    monkeypatch.setattr(launcher, "push", calls.append)
    return calls


def test_show_marks_arms_and_pushes(places: Path, pushed: list[Path]) -> None:
    """With every seed finished on main's code, --show marks the arm shown."""
    results = places / "results"
    for seed in (0, 1):
        finished_run(results, "batch-mlp", seed, SHA, dirty=False)
    shell = FakeShell()
    argv = ["linear", "batch-mlp", "--seeds", "0-1", "--show"]
    assert launcher.main(argv, shell) == 0
    assert launcher.read_status(results, "linear") == {"batch-mlp": "shown"}
    assert pushed == [results]
    assert not jobs(shell)


def test_show_takes_a_passed_review_off_main(places: Path, pushed: list[Path]) -> None:
    """A run off main can be shown once its commit's review passed."""
    results = places / "results"
    finished_run(results, "batch-mlp", 0, SHA, dirty=False)
    review = results / "runs" / "_reviews" / f"{SHA}.md"
    review.parent.mkdir(parents=True)
    review.write_text(launcher.PASS)
    argv = ["linear", "batch-mlp", "--seeds", "0", "--show"]
    assert launcher.main(argv, FakeShell(on_main=False)) == 0


@pytest.mark.parametrize(
    ("dirty", "on_main", "seeds", "why"),
    [
        (False, True, "0-1", "seed 1 has no finished run"),
        (True, True, "0", "not committed"),
        (False, False, "0", "no passed review"),
    ],
)
def test_show_refuses_an_arm_not_ready(
    places: Path,
    pushed: list[Path],
    capsys: pytest.CaptureFixture[str],
    dirty: bool,
    on_main: bool,
    seeds: str,
    why: str,
) -> None:
    """A missing seed, code not committed, or no review stops --show."""
    results = places / "results"
    finished_run(results, "batch-mlp", 0, SHA, dirty=dirty)
    argv = ["linear", "batch-mlp", "--seeds", seeds, "--show"]
    assert launcher.main(argv, FakeShell(on_main=on_main)) == 1
    assert why in capsys.readouterr().err
    assert launcher.read_status(results, "linear") == {}
    assert pushed == []


def test_drop_keeps_the_other_arms(places: Path, pushed: list[Path]) -> None:
    """--drop marks the arm dropped with its reason, and keeps the rest."""
    results = places / "results"
    launcher.write_status(results, "linear", {"batch-gbt": "shown"})
    argv = ["linear", "batch-mlp", "--drop", "fails at both slopes"]
    assert launcher.main(argv, FakeShell()) == 0
    assert launcher.read_status(results, "linear") == {
        "batch-gbt": "shown",
        "batch-mlp": "dropped: fails at both slopes",
    }
    assert pushed == [results]


def test_drop_needs_a_reason(
    places: Path, pushed: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """An empty reason is refused, and nothing is pushed."""
    assert launcher.main(["linear", "batch-mlp", "--drop", " "], FakeShell()) == 1
    assert "not shown or dropped" in capsys.readouterr().err
    assert pushed == []


def test_show_and_drop_exclude_each_other() -> None:
    """--show with --drop is an error."""
    with pytest.raises(SystemExit):
        launcher.main(["linear", "a", "--show", "--drop", "x"], FakeShell())


def test_a_dry_decision_writes_nothing(places: Path, pushed: list[Path]) -> None:
    """--dry-run with --drop writes and pushes nothing."""
    shell = FakeShell(dry=True)
    assert launcher.main(["linear", "batch-mlp", "--drop", "x"], shell) == 0
    assert launcher.read_status(places / "results", "linear") == {}
    assert pushed == []


def test_show_checks_every_seed_already_there(
    places: Path, pushed: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """A seed outside --seeds is drawn too, so its problems stop --show."""
    results = places / "results"
    finished_run(results, "batch-mlp", 0, SHA, dirty=False)
    finished_run(results, "batch-mlp", 1, SHA, dirty=True)
    argv = ["linear", "batch-mlp", "--seeds", "0", "--show"]
    assert launcher.main(argv, FakeShell()) == 1
    assert "seed 1 ran on code not committed" in capsys.readouterr().err
    assert pushed == []


def test_skipjack_reviews_then_submits(capsys: pytest.CaptureFixture[str]) -> None:
    """Off main, the review runs and passes before the one SSH submission,
    which runs every arm and seed and queues no pueue job."""
    shell = FakeShell(on_main=False)
    argv = ["linear", "batch-mlp", "batch-transformer", "--seeds", "0-1"]
    assert launcher.main([*argv, "--skipjack", "--issue", "159"], shell) == 0
    names = [cmd[0] for cmd in shell.log]
    assert names.index(launcher.REVIEW) < names.index("ssh")
    assert not [cmd for cmd in shell.log if cmd[:2] == ["pueue", "add"]]
    assert shell.stdin is not None
    assert "--array=0-3" in shell.stdin
    assert "--job-name=q159-linear-aaaaaaa" in shell.stdin
    assert "array 101, pusher 102, marker 103" in capsys.readouterr().out


def test_skipjack_refuses_a_failed_review(capsys: pytest.CaptureFixture[str]) -> None:
    """A review that fails, or gives no verdict, submits nothing."""
    for code, why in ((2, "failed"), (1, "no verdict")):
        shell = FakeShell(on_main=False, review_exit=code)
        assert launcher.main(["linear", "batch-mlp", "--skipjack"], shell) == 1
        assert shell.stdin is None
        assert why in capsys.readouterr().err


def test_skipjack_needs_a_login(capsys: pytest.CaptureFixture[str]) -> None:
    """Without the login's socket, nothing is reviewed or submitted."""
    shell = FakeShell(on_main=False, socket=False)
    assert launcher.main(["linear", "batch-mlp", "--skipjack"], shell) == 1
    assert "ssh skipjack" in capsys.readouterr().err
    assert not [cmd for cmd in shell.log if cmd[0] in (launcher.REVIEW, "ssh")]


def test_skipjack_on_main_needs_no_review() -> None:
    """A commit on main is submitted without a review."""
    shell = FakeShell()
    assert launcher.main(["linear", "batch-mlp", "--skipjack"], shell) == 0
    assert not [cmd for cmd in shell.log if cmd[0] == launcher.REVIEW]
    assert shell.stdin is not None


def test_skipjack_gpu_gives_each_task_a_gpu() -> None:
    """--gpu asks for a GPU per task on --partition, and makes the worker's
    environment once, before the array."""
    shell = FakeShell()
    argv = ["linear", "batch-qwen", "--skipjack", "--gpu", "--partition", "a100"]
    assert launcher.main(argv, shell) == 0
    assert shell.stdin is not None
    assert "--gres=gpu:1" in shell.stdin
    assert "--partition=a100 --job-name=linear-aaaaaaa " in shell.stdin
    assert "--partition=low --job-name=linear-aaaaaaa-push" in shell.stdin
    sync = shell.stdin.index("sync -q --locked --project benchmarks/qwen")
    assert sync < shell.stdin.index("array=$(sbatch")


def test_skipjack_gpu_goes_to_every_gpu_partition_by_default() -> None:
    """Without --partition, a GPU array may start on any GPU partition, and
    its Transformers train on the GPU. The pusher stays on the CPU."""
    shell = FakeShell()
    argv = ["linear", "batch-transformer", "batch-qwen", "--skipjack", "--gpu"]
    assert launcher.main(argv, shell) == 0
    assert shell.stdin is not None
    partitions = ",".join(launcher.GPU_PARTITIONS)
    assert f"--partition={partitions} --job-name=linear-aaaaaaa " in shell.stdin
    assert "--partition=low --job-name=linear-aaaaaaa-push" in shell.stdin
    assert "--device auto" in shell.stdin
    assert "--device cpu" not in shell.stdin


def test_skipjack_gpu_refuses_an_arm_that_cannot_use_it(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An MLP would leave a billed GPU idle, so --gpu submits nothing."""
    shell = FakeShell()
    argv = ["linear", "batch-transformer", "batch-mlp", "--skipjack", "--gpu"]
    assert launcher.main(argv, shell) == 1
    assert "batch-mlp cannot use a GPU" in capsys.readouterr().err
    assert shell.stdin is None


def test_skipjack_gpu_refuses_the_cpu_partition(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The low partition has no GPUs, so Slurm would refuse the array."""
    argv = ["linear", "batch-transformer", "--skipjack", "--gpu"]
    for partition in ("low", "l40s,low"):
        shell = FakeShell()
        with pytest.raises(SystemExit):
            launcher.main([*argv, "--partition", partition], shell)
        assert "low has no GPUs" in capsys.readouterr().err
        assert shell.log == []


def test_a_gpu_arm_needs_skipjack_gpu(capsys: pytest.CaptureFixture[str]) -> None:
    """batch-qwen refuses to queue on the Mac or on Skipjack's CPUs."""
    choices: list[list[str]] = [[], ["--skipjack"]]
    for extra in choices:
        shell = FakeShell()
        with pytest.raises(SystemExit):
            launcher.main(["linear", "batch-qwen", *extra], shell)
        assert "need --skipjack --gpu" in capsys.readouterr().err
        assert shell.log == []


def test_gpu_needs_skipjack(capsys: pytest.CaptureFixture[str]) -> None:
    """--gpu and --partition mean nothing to pueue, so they refuse."""
    for extra in (["--gpu"], ["--partition", "a100"]):
        with pytest.raises(SystemExit):
            launcher.main(["linear", "batch-mlp", *extra], FakeShell())
        assert "need --skipjack" in capsys.readouterr().err


def test_last_only_reaches_every_job() -> None:
    """--last-only passes to run_settings.py in each job."""
    shell = FakeShell()
    launcher.main(["linear", "batch-mlp", "--seeds", "0,1", "--last-only"], shell)
    assert all("--last-only" in job for job in jobs(shell))
    shell = FakeShell()
    launcher.main(["linear", "batch-mlp", "--seeds", "0"], shell)
    assert not any("--last-only" in job for job in jobs(shell))


def test_show_refuses_a_pilot_scored_at_one_checkpoint(
    places: Path, pushed: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """A --last-only run is scored at t = T alone, so it is not shown."""
    results = places / "results"
    finished_run(results, "batch-mlp", 0, SHA, dirty=False, checkpoints=(500,))
    argv = ["linear", "batch-mlp", "--seeds", "0", "--show"]
    assert launcher.main(argv, FakeShell()) == 1
    assert "pilot" in capsys.readouterr().err
    assert not pushed


def test_scratch_queues_the_snapshot_with_no_review(tmp_path: Path) -> None:
    """--scratch snapshots the working tree, pushes it to refs/scratch, and
    queues one seed in the scratch group, writing under the topic, with no
    review and nothing pushed to the results clone."""
    shell = FakeShell(status=" M experiments/run_settings.py", on_main=False)
    assert launcher.main(["linear", "batch-mlp", "--scratch", "lr"], shell) == 0
    assert ["git", "push", "-q", "origin", f"{SNAP}:refs/scratch/{SNAP}"] in shell.log
    assert not [cmd for cmd in shell.log if cmd[0] == launcher.REVIEW]
    assert ["pueue", "group", "add", "scratch"] in shell.log
    (job,) = jobs(shell)
    topic = tmp_path / "code" / "scratch" / "lr"
    assert option(job, "-g") == "scratch"
    assert option(job, "-w") == str(tmp_path / "code" / SNAP)
    assert option(job, "-l") == "scratch · lr · linear · batch-mlp · seed0"
    assert option(job, "--export") == str(topic)
    assert option(job, "--runs") == str(topic / "checkpoints" / SNAP)
    assert option(job, "--track-as") == "scratch/lr/linear"
    assert "--replace" in job
    assert "--push" not in job


def test_scratch_reuses_a_pushed_snapshot_and_takes_prolearn_scratch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A snapshot already on the remote is not pushed again, and
    $PROLEARN_SCRATCH moves the topics."""
    monkeypatch.setenv("PROLEARN_SCRATCH", str(tmp_path / "s"))
    shell = FakeShell(tag="ref")
    args = ["linear", "batch-mlp", "--scratch", "lr", "--seeds", "0-1"]
    assert launcher.main(args, shell) == 0
    assert not [cmd for cmd in shell.log if cmd[:2] == ["git", "push"]]
    assert [option(job, "--export") for job in jobs(shell)] == [
        str(tmp_path / "s" / "lr")
    ] * 2


def test_scratch_submits_to_skipjack_with_no_review() -> None:
    """--scratch --skipjack sends the scratch script, which runs the snapshot."""
    shell = FakeShell(on_main=False)
    args = ["linear", "batch-mlp", "--scratch", "lr", "--skipjack"]
    assert launcher.main(args, shell) == 0
    assert not [cmd for cmd in shell.log if cmd[0] == launcher.REVIEW]
    assert shell.stdin is not None
    assert f"refs/scratch/{SNAP}" in shell.stdin
    assert "push_runs" not in shell.stdin
    assert not jobs(shell)


@pytest.mark.parametrize(
    ("extra", "scored"), [([], ["--last-only"]), (["--curve"], [])]
)
def test_scratch_scores_t_alone_unless_asked_for_the_curve(
    extra: list[str], scored: list[str]
) -> None:
    """A scratch run is scored at t = T alone, and --curve scores every
    checkpoint."""
    shell = FakeShell(on_main=False)
    assert launcher.main(["linear", "batch-mlp", "--scratch", "lr", *extra], shell) == 0
    (job,) = jobs(shell)
    assert [arg for arg in job if arg == "--last-only"] == scored


def test_a_scratch_sweep_on_skipjack_is_scored_at_t_alone() -> None:
    """--scratch --skipjack passes --last-only to each job of the array."""
    shell = FakeShell(on_main=False)
    args = ["linear", "batch-mlp", "--scratch", "lr", "--skipjack"]
    assert launcher.main(args, shell) == 0
    assert shell.stdin is not None
    assert "--last-only" in shell.stdin


@pytest.mark.parametrize(
    "extra",
    [
        ["--scratch", "Bad_Topic"],
        ["--scratch", "lr", "--show"],
        ["--curve"],
        ["--scratch", "lr", "--curve", "--last-only"],
    ],
)
def test_scratch_refuses_a_bad_topic_or_a_decision(extra: list[str]) -> None:
    """A topic takes a-z, 0-9 and -, scratch never shows or drops arms, and
    --curve goes only with --scratch, never with --last-only."""
    with pytest.raises(SystemExit):
        launcher.main(["linear", "batch-mlp", *extra], FakeShell())


@pytest.mark.parametrize(
    ("extra", "shell"),
    [
        (["--seeds", "9"], FakeShell()),
        (["--skipjack"], FakeShell(socket=False)),
    ],
)
def test_a_refused_scratch_launch_pushes_no_snapshot(
    extra: list[str], shell: FakeShell, capsys: pytest.CaptureFixture[str]
) -> None:
    """A seed out of range or a closed login stops a scratch launch before
    its snapshot is pushed."""
    args = ["linear", "batch-mlp", "--scratch", "lr", *extra]
    assert launcher.main(args, shell) == 1
    assert not [cmd for cmd in shell.log if cmd[:2] == ["git", "push"]]
    assert capsys.readouterr().err


@pytest.mark.parametrize("extra", [[], ["--skipjack"]])
def test_a_scratch_launch_prints_its_heat_map_command(
    extra: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    """A scratch launch, on the Mac or on Skipjack, prints the command that
    draws its topic's heat map."""
    shell = FakeShell(on_main=False)
    args = ["linear", "batch-mlp", "--scratch", "lr", *extra]
    assert launcher.main(args, shell) == 0
    assert "experiments/scratch_heat.py lr linear" in capsys.readouterr().out
