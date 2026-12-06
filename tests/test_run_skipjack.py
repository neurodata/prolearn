"""Tests for the Bash that submits a sweep to Skipjack."""

from __future__ import annotations

import shutil
import subprocess

import pytest
from run_skipjack import (
    SCRATCH_EXPORT,
    SCRATCH_TOPICS,
    WITH,
    Sweep,
    job_ids,
    options,
    scratch_script,
    script,
)

SHA = "b" * 40


def sweep(**kwargs: object) -> Sweep:
    """A sweep of two arms and two seeds."""
    tasks = [("batch-mlp", 0), ("batch-mlp", 1), ("online-mlp", 0), ("online-mlp", 1)]
    return Sweep(setting="linear-drift-steep", sha=SHA, tasks=tasks, **kwargs)  # type: ignore[arg-type]


def test_the_array_runs_each_task_on_its_arm_and_seed() -> None:
    """The array has a task per arm and seed, read from two Bash arrays."""
    text = script(sweep())
    assert "--array=0-3" in text
    assert "ARMS=(batch-mlp batch-mlp online-mlp online-mlp)" in text
    assert "SEEDS=(0 1 0 1)" in text
    assert "--cpus-per-task=4" in text
    assert "--time=12:00:00" in text
    assert "--account=jvogels3 --comment=accept_cost --partition=low" in text
    assert f"--export {'/weka/scratch/jhu/jvogels3'}/prolearn-results --push" in text
    assert "--device cpu" in text
    assert "torch-cuda" not in text
    assert "UV_PROJECT_ENVIRONMENT" not in text


def test_the_pusher_starts_with_the_array_and_stops_after_it() -> None:
    """The pusher waits for the array to start, and the marker for it to end,
    with $array left for Bash to fill in."""
    text = script(sweep())
    assert '"--dependency=after:$array"' in text
    assert '"--dependency=afterany:$array"' in text
    assert "push_runs.py /weka/scratch/jhu/jvogels3/prolearn-results --every 10" in text
    assert text.rstrip().endswith('echo "jobs: $array $pusher $marker"')


def test_the_clone_is_brought_up_to_date_before_the_array() -> None:
    """The setup pushes and syncs the results clone before it submits."""
    text = script(sweep())
    sync = "push_runs.py /weka/scratch/jhu/jvogels3/prolearn-results)\n"
    assert sync in text
    assert text.index(sync) < text.index("array=$(sbatch")


def test_scheduling_maps_to_slurm() -> None:
    """--at, --after and --hold become --begin, afterok and --hold."""
    found = options(sweep(begin="now+1hour", after=["7", "8"], hold=True))
    assert found == ["--begin=now+1hour", "--dependency=afterok:7:8", "--hold"]
    assert options(sweep()) == []


def test_the_name_carries_the_issue() -> None:
    """With an issue, the jobs' name starts with q and its number."""
    assert sweep().name == "linear-drift-steep-bbbbbbb"
    assert sweep(issue=159).name == "q159-linear-drift-steep-bbbbbbb"


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_the_script_is_valid_bash() -> None:
    """Bash parses the whole script, heredocs included."""
    text = script(sweep(begin="now", after=["1"], hold=True, issue=3))
    subprocess.run(["bash", "-n"], input=text, text=True, check=True)


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, ""),
        ("", ""),
        ("/a/tracker", "--with|/a/tracker|"),
        ("/a/tracker::rich", "--with|/a/tracker|--with|rich|"),
    ],
)
def test_each_task_adds_the_packages_of_its_prolearn_with(
    value: str | None, expected: str
) -> None:
    """Each package in the job's $PROLEARN_WITH becomes a --with, under set -u."""
    env = {"PATH": "/usr/bin:/bin"}
    if value is not None:
        env["PROLEARN_WITH"] = value
    shown = 'for word in ${WITH[@]+"${WITH[@]}"}; do printf "%s|" "$word"; done\n'
    done = subprocess.run(
        ["bash", "-c", f"set -euo pipefail\n{WITH}{shown}"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout == expected
    assert '--no-sync ${WITH[@]+"${WITH[@]}"} python' in script(sweep())


def test_job_ids_come_from_the_last_jobs_line() -> None:
    """The ids are read from the script's last line, and their absence fails."""
    assert job_ids("noise\njobs: 1 2 3\n") == ["1", "2", "3"]
    with pytest.raises(ValueError, match="no job ids"):
        job_ids("Submitted\n")


def test_a_cpu_sweep_asks_for_no_gpu_and_syncs_no_worker() -> None:
    """By default the array runs on the low partition's CPUs."""
    text = script(sweep())
    assert "--gres" not in text
    assert "--project" not in text
    assert "--device cpu" in text
    assert "torch-cuda" not in text
    assert "UV_PROJECT_ENVIRONMENT" not in text
    assert "export HF_HOME=/weka/scratch/jhu/jvogels3/hf-cache" in text


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_a_gpu_sweep_is_valid_bash() -> None:
    """With GPUs and a worker to sync, Bash still parses the script."""
    text = script(sweep(gpus=1, partition="a100", sync=["benchmarks/qwen"]))
    assert "--gres=gpu:1" in text
    assert "--device auto" in text
    subprocess.run(["bash", "-n"], input=text, text=True, check=True)


def test_a_gpu_sweep_runs_in_its_cuda_environment() -> None:
    """On Linux the torch extra is torch's CPU build, so a GPU sweep syncs the
    torch-cuda extra into an environment of its own, its tasks run in it, and
    each task stops before training if torch sees no GPU."""
    text = script(sweep(gpus=1, partition="l40s"))
    cuda = f"/weka/scratch/jhu/jvogels3/prolearn-code/{SHA}/.venv-cuda"
    sync = f"UV_PROJECT_ENVIRONMENT={cuda} $HOME/.local/bin/uv sync -q --locked"
    assert f"{sync} --extra torch-cuda --extra plot --extra benchmarks" in text
    # The checkout's own environment, which the pusher uses, stays as it was.
    assert "sync -q --locked --extra torch --extra plot" in text
    task = text[text.index("ARMS=(") :]
    check = task.index("torch.cuda.is_available()")
    assert task.index(f"export UV_PROJECT_ENVIRONMENT={cuda}") < check
    assert check < task.index("run_settings.py")


def test_last_only_reaches_each_task() -> None:
    """A pilot sweep scores each task at the last checkpoint alone."""
    assert "--last-only" in script(sweep(last_only=True))
    assert "--last-only" not in script(sweep())


def test_each_task_pushes_with_the_deploy_key() -> None:
    """A task's push on write uses the deploy key, as the pusher's does."""
    text = script(sweep())
    task = text[text.index("ARMS=(") : text.index("run_settings.py")]
    assert 'GIT_SSH_COMMAND="ssh -i $HOME/.ssh/prolearn_deploy' in task


def test_a_scratch_sweep_runs_its_snapshot_and_pushes_nothing() -> None:
    """A scratch sweep fetches its snapshot, runs from the topic's folder,
    exports outside the results clone, and submits the array alone."""
    text = scratch_script(sweep(scratch="lr"))
    assert f"refs/scratch/{SHA}" in text
    assert f"{SCRATCH_TOPICS}/lr/code/{SHA}" in text
    assert f"--export {SCRATCH_EXPORT}/lr " in text
    assert f"--runs {SCRATCH_TOPICS}/lr/checkpoints/{SHA} " in text
    assert "--replace --track-as scratch/lr/linear-drift-steep" in text
    assert "--push" not in text
    assert "prolearn-results" not in text
    assert "push_runs" not in text
    assert text.count("sbatch --parsable") == 1
    assert text.rstrip().endswith('echo "jobs: $array"')
    assert sweep(scratch="lr").name == "s-lr-linear-drift-steep"


def test_a_scratch_sweep_needs_a_topic() -> None:
    """scratch_script refuses a sweep with no topic."""
    with pytest.raises(ValueError, match="topic"):
        scratch_script(sweep())


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_a_scratch_script_is_valid_bash() -> None:
    """Bash parses a scratch script, on the CPU and on a GPU."""
    none: list[str] = []
    for gpus, sync in ((0, none), (1, ["benchmarks/qwen"])):
        text = scratch_script(sweep(scratch="lr", last_only=True, gpus=gpus, sync=sync))
        subprocess.run(["bash", "-n"], input=text, text=True, check=True)
