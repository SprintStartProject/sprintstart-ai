"""Builds the benchmark project as a git repository with a scripted history.

Usage::

    uv run python -m benchmarks.exit_interview.build_project <target-dir>

The target must be empty or a fresh ``git init`` without commits. The project tree in
``project/`` is the final state; ``history.yaml`` says who wrote which part of each
file and when. The answer key (``facts.yaml``) never goes into the target.
"""

import math
import os
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel

HERE = Path(__file__).parent
PROJECT = HERE / "project"
HISTORY = HERE / "history.yaml"
COMMIT_HOUR = "T10:30:00+01:00"


class Author(BaseModel):
    """A person in the history, as git records them."""

    name: str
    email: str


class Replacement(BaseModel):
    """A passage of a file and what an experiment put in its place."""

    old: str
    new: str


class Extra(BaseModel):
    """A commit outside the growth plan: an experiment, or putting a file back."""

    author: str
    date: date
    message: str
    file: str
    replace: Replacement | None = None
    restore: bool = False


class History(BaseModel):
    """The whole scripted history, as written in ``history.yaml``."""

    authors: dict[str, Author]
    files: dict[str, list[tuple[str, date, float, str]]]
    extra: list[Extra] = []


@dataclass(frozen=True)
class Step:
    """One author committing the first ``share`` of a file's final lines."""

    path: str
    share: float


@dataclass
class Commit:
    """Everything one author commits on one day."""

    day: date
    author: str
    message: str
    steps: list[Step] = field(default_factory=list[Step])
    extra: Extra | None = None


def load_history() -> History:
    """Reads and validates ``history.yaml``."""
    return History.model_validate(yaml.safe_load(HISTORY.read_text(encoding="utf-8")))


def load_commits(history: History) -> list[Commit]:
    """Groups the history's steps into commits, oldest first, extras included."""
    grouped: dict[tuple[date, str], Commit] = {}
    for path, steps in history.files.items():
        for author, day, share, message in steps:
            commit = grouped.setdefault((day, author), Commit(day, author, message))
            commit.steps.append(Step(path, share))
    extras = [Commit(e.date, e.author, e.message, extra=e) for e in history.extra]
    commits = [*grouped.values(), *extras]
    return sorted(commits, key=lambda c: (c.day, c.extra is not None, c.author))


def prefix(path: str, share: float) -> str:
    """The first ``share`` of a file's final lines, rounded up."""
    lines = (PROJECT / path).read_text(encoding="utf-8").splitlines(keepends=True)
    return "".join(lines[: math.ceil(share * len(lines))])


def git(target: Path, *args: str, env: dict[str, str] | None = None) -> str:
    """Runs git in the target repository and returns its output."""
    result = subprocess.run(
        ["git", *args],
        cwd=target,
        env={**os.environ, **(env or {})},
        check=True,
        capture_output=True,
        encoding="utf-8",
    )
    return result.stdout


def write(target: Path, path: str, content: str) -> None:
    """Writes one file of the target, with LF line endings."""
    file = target / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(content.encode("utf-8"))


def author_env(person: Author, day: date) -> dict[str, str]:
    """The environment that makes git record ``person`` as author and committer."""
    stamp = day.isoformat() + COMMIT_HOUR
    return {
        "GIT_AUTHOR_NAME": person.name,
        "GIT_AUTHOR_EMAIL": person.email,
        "GIT_AUTHOR_DATE": stamp,
        "GIT_COMMITTER_NAME": person.name,
        "GIT_COMMITTER_EMAIL": person.email,
        "GIT_COMMITTER_DATE": stamp,
    }


class Builder:
    """Replays the scripted history into a git repository."""

    def __init__(self, target: Path, authors: dict[str, Author]) -> None:
        self.target = target
        self.authors = authors
        self.stashed: dict[str, str] = {}

    def apply(self, commit: Commit) -> None:
        """Writes one commit's files and commits them as its author, on its date."""
        if commit.extra is None:
            for step in commit.steps:
                write(self.target, step.path, prefix(step.path, step.share))
        else:
            self.apply_extra(commit.extra)
        git(self.target, "add", "-A")
        env = author_env(self.authors[commit.author], commit.day)
        git(self.target, "commit", "-q", "-m", commit.message, env=env)

    def apply_extra(self, extra: Extra) -> None:
        """Replaces a passage of a file for a while, or puts the file back."""
        if extra.restore:
            write(self.target, extra.file, self.stashed.pop(extra.file))
            return
        if extra.replace is None:
            raise ValueError(f"{extra.message}: an extra needs `replace` or `restore`")
        current = (self.target / extra.file).read_text(encoding="utf-8")
        if current.count(extra.replace.old) != 1:
            raise ValueError(f"{extra.file}: the passage must occur exactly once")
        self.stashed[extra.file] = current
        changed = current.replace(extra.replace.old, extra.replace.new)
        write(self.target, extra.file, changed)


def check_complete(target: Path) -> list[str]:
    """Files whose final content differs from the project tree, or that are missing."""
    problems: list[str] = []
    for file in sorted(PROJECT.rglob("*")):
        if not file.is_file():
            continue
        relative = file.relative_to(PROJECT).as_posix()
        built = target / relative
        if not built.exists():
            problems.append(f"missing: {relative}")
        elif built.read_bytes() != file.read_bytes():
            problems.append(f"differs: {relative}")
    return problems


def has_commits(target: Path) -> bool:
    """Whether the repository at ``target`` has at least one commit."""
    head = ["git", "rev-parse", "HEAD"]
    return subprocess.run(head, cwd=target, capture_output=True).returncode == 0


def prepare(target: Path) -> None:
    """Makes sure the target is empty or a git repository without commits."""
    target.mkdir(parents=True, exist_ok=True)
    if (target / ".git").exists():
        if has_commits(target):
            raise SystemExit(f"{target} already has commits")
    elif any(target.iterdir()):
        raise SystemExit(f"{target} is not empty")
    else:
        git(target, "init", "-q", "-b", "main")
    git(target, "config", "core.autocrlf", "false")


def build(target: Path) -> list[str]:
    """Builds the project into ``target`` and returns what does not match the tree."""
    prepare(target)
    history = load_history()
    builder = Builder(target, history.authors)
    commits = load_commits(history)
    for commit in commits:
        builder.apply(commit)
    counts = Counter(commit.author for commit in commits)
    print(f"{len(commits)} commits: {dict(counts)}")
    return check_complete(target)


def main(argv: list[str]) -> int:
    """Builds the project into the directory named on the command line."""
    if len(argv) != 1:
        print(__doc__)
        return 2
    problems = build(Path(argv[0]).resolve())
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
