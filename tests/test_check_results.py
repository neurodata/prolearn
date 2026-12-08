"""The required check on the published arms a pull request changes."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest
from check_results import problems

ROOT = Path(__file__).resolve().parents[1]
ARM = Path("results") / "periodic-poisson" / "batch-mlp"
SEEDS = range(5)


def git(repo: Path, *args: str) -> str:
    """Run git in ``repo`` and return its output."""
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()


def commit(repo: Path, message: str) -> str:
    """Commit everything, and return the commit."""
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "--allow-empty", "-m", message)
    return git(repo, "rev-parse", "HEAD")


def publish(repo: Path, tree: str) -> None:
    """Copy the committed arm in, with each run's tree set to ``tree``."""
    shutil.copytree(ROOT / ARM, repo / ARM, dirs_exist_ok=True)
    for config in (repo / ARM).glob("seed*/config.json"):
        data = json.loads(config.read_text())
        config.write_text(json.dumps({**data, "tree": tree}))


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repository whose main has one commit of code, and a pull request
    branch from it."""
    if not (ROOT / ARM).is_dir():
        pytest.skip(f"no {ARM} to copy")
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "user.name", "t")
    git(repo, "config", "user.email", "t@t")
    (repo / "code.py").write_text("x = 1\n")
    commit(repo, "code")
    git(repo, "checkout", "-q", "-b", "pr")
    return repo


def main_tree(repo: Path) -> str:
    """The tree of main's last commit."""
    return git(repo, "rev-parse", "main^{tree}")


def check(repo: Path) -> list[str]:
    """The problems the check finds, against main."""
    return problems(repo, "main", SEEDS)


def test_a_complete_arm_of_code_on_main_passes(repo: Path) -> None:
    """Every seed, finished, of code on main, passes."""
    publish(repo, main_tree(repo))
    commit(repo, "publish")
    assert check(repo) == []


def drop_seed(arm: Path) -> None:
    """Remove the last seed."""
    shutil.rmtree(arm / "seed4")


def fail_seed(arm: Path) -> None:
    """Mark the first seed failed."""
    (arm / "seed0" / "failed.json").write_text("{}")


def cut_seed(arm: Path) -> None:
    """Keep only the first checkpoint of the second seed."""
    metrics = arm / "seed1" / "metrics.jsonl"
    metrics.write_text(metrics.read_text().splitlines()[0] + "\n")


def break_seed(arm: Path) -> None:
    """Make the third seed's config not JSON."""
    (arm / "seed2" / "config.json").write_text("not json")


def relabel_seed(arm: Path) -> None:
    """Record seed 5 in the last seed's folder, so five folders hold four of
    the five seeds."""
    config = arm / "seed4" / "config.json"
    data = json.loads(config.read_text())
    data["seed"] = 5
    data["run"]["seed"] = 5
    config.write_text(json.dumps(data))


@pytest.mark.parametrize(
    ("change", "why"),
    [
        (drop_seed, "no seed 4"),
        (fail_seed, "it failed"),
        (cut_seed, "seed1: no record at every planned checkpoint"),
        (break_seed, "seed2: config.json or its metrics"),
        (relabel_seed, "seed4: its run records seed [5, 5]"),
    ],
    ids=["missing-seed", "failed", "unfinished", "malformed", "relabeled"],
)
def test_an_incomplete_arm_fails(
    repo: Path, change: Callable[[Path], object], why: str
) -> None:
    """A missing, failed, unfinished, malformed or relabeled seed fails."""
    publish(repo, main_tree(repo))
    change(repo / ARM)
    commit(repo, "publish")
    assert any(why in line for line in check(repo)), check(repo)


def test_a_tree_from_the_pull_request_fails(repo: Path) -> None:
    """A run of code that only the pull request holds is not of code on
    main, though the merge commit's history holds it."""
    (repo / "code.py").write_text("x = 2\n")
    commit(repo, "unreviewed code")
    publish(repo, git(repo, "rev-parse", "HEAD^{tree}"))
    commit(repo, "publish")
    assert all("is not on main" in line for line in check(repo))
    assert len(check(repo)) == len(SEEDS)


def test_an_invalid_result_fails(repo: Path) -> None:
    """An arm whose runs break the result schema fails."""
    publish(repo, main_tree(repo))
    config = repo / ARM / "seed0" / "config.json"
    data = json.loads(config.read_text())
    config.write_text(json.dumps({**data, "run": {**data["run"], "seed": "zero"}}))
    commit(repo, "publish")
    assert any("not a valid result" in line for line in check(repo)), check(repo)


@pytest.fixture
def published(repo: Path) -> Path:
    """The repository with the arm already published on main."""
    git(repo, "checkout", "-q", "main")
    publish(repo, main_tree(repo))
    commit(repo, "publish")
    git(repo, "checkout", "-q", "-B", "pr")
    return repo


def test_removing_a_whole_arm_passes(published: Path) -> None:
    """Removing a whole arm is a choice, not an incomplete arm."""
    shutil.rmtree(published / ARM)
    commit(published, "unpublish the arm")
    assert check(published) == []


def test_removing_some_seeds_of_a_kept_arm_fails(published: Path) -> None:
    """An arm that stays must keep every seed."""
    shutil.rmtree(published / ARM / "seed2")
    commit(published, "drop a seed")
    assert check(published) == ["periodic-poisson/batch-mlp: no seed 2"]


def test_an_untouched_arm_is_not_checked(published: Path) -> None:
    """Only the arms a pull request changes are checked."""
    (published / "code.py").write_text("x = 3\n")
    commit(published, "code only")
    assert check(published) == []
