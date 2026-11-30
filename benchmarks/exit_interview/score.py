"""Turns judged transcripts into the benchmark's numbers.

Everything here is deterministic: the LLM only produces the judgments, and those are
stored next to the transcripts so a score can be recomputed and checked by hand.
"""

import re
from dataclasses import dataclass
from statistics import mean, pstdev

from pydantic import BaseModel

from benchmarks.exit_interview.catalog import (
    Fact,
    FactId,
    FactKind,
    LineSpan,
    line_span,
)
from benchmarks.exit_interview.judge import Judgment
from benchmarks.exit_interview.transcript import Transcript, Turn

RECALL_AT = (10, 25, 50)
LINE_SLACK = 3
_LINE = re.compile(r"(?:#L|\bline\s+)(\d+)", re.IGNORECASE)


class RunScore(BaseModel):
    """The numbers of one interview run."""

    recall_at: dict[int, float]
    wasted: float
    grounding_file: float
    grounding_line: float
    fidelity: float
    turns: int
    minutes: float
    turns_per_fact: float | None


@dataclass(frozen=True)
class Scope:
    """What a run is measured against: the facts this persona could have told."""

    tellable: dict[FactId, Fact]
    all_facts: dict[FactId, Fact]


def recovered(
    turns: list[Turn], judgments: list[Judgment], scope: Scope
) -> set[FactId]:
    """Tellable, non-decoy facts that a recorded answer stated correctly."""
    found: set[FactId] = set()
    for turn, judgment in zip(turns, judgments, strict=True):
        if turn.recorded is None:
            continue
        found.update(f for f in judgment.answer_facts if f in scope.tellable)
    return {f for f in found if scope.tellable[f].counts_for_recall}


def is_wasted(judgment: Judgment, scope: Scope) -> bool:
    """A question about no fact, a documented fact, or one this person cannot tell."""
    target = judgment.question_fact
    if target is None or target not in scope.tellable:
        return True
    return scope.all_facts[target].kind is FactKind.DECOY


def points_at(turn: Turn, span: LineSpan) -> tuple[bool, bool]:
    """Whether a question names the span's file, and a line within the slack of it."""
    text = " ".join([turn.question, *turn.files, turn.link or ""])
    file_hit = span.path in text or span.path.rsplit("/", 1)[-1] in turn.question
    lines = [int(found) for found in _LINE.findall(text)]
    line_hit = file_hit and any(span.covers(line, LINE_SLACK) for line in lines)
    return file_hit, line_hit


def grounding(transcript: Transcript, judgments: list[Judgment], scope: Scope):
    """Shares of targeted questions that name the right file, and the right line."""
    hits: list[tuple[bool, bool]] = []
    for turn, judgment in zip(transcript.turns, judgments, strict=True):
        target = judgment.question_fact
        span = line_span(scope.all_facts[target]) if target else None
        if span is not None:
            hits.append(points_at(turn, span))
    if not hits:
        return 0.0, 0.0
    return share([f for f, _ in hits]), share([line for _, line in hits])


def share(flags: list[bool]) -> float:
    """The share of true values, 0 for an empty list."""
    return sum(flags) / len(flags) if flags else 0.0


def fidelity(transcript: Transcript, judgments: list[Judgment]) -> float:
    """The share of recorded answers that state at least one fact correctly."""
    pairs = zip(transcript.turns, judgments, strict=True)
    graded = [bool(j.answer_facts) for t, j in pairs if t.recorded is not None]
    return share(graded)


def score_run(
    transcript: Transcript, judgments: list[Judgment], scope: Scope
) -> RunScore:
    """All numbers of one run."""
    recallable = [f for f in scope.tellable.values() if f.counts_for_recall]
    turns = transcript.turns
    recall = {
        n: len(recovered(turns[:n], judgments[:n], scope)) / max(len(recallable), 1)
        for n in RECALL_AT
    }
    found = len(recovered(turns, judgments, scope))
    file_share, line_share = grounding(transcript, judgments, scope)
    return RunScore(
        recall_at=recall,
        wasted=share([is_wasted(j, scope) for j in judgments]),
        grounding_file=file_share,
        grounding_line=line_share,
        fidelity=fidelity(transcript, judgments),
        turns=len(turns),
        minutes=transcript.minutes,
        turns_per_fact=len(turns) / found if found else None,
    )


def summary(scores: list[RunScore]) -> dict[str, tuple[float, float]]:
    """Mean and spread of every metric over several runs."""
    columns: dict[str, list[float]] = {
        **{f"recall@{n}": [s.recall_at[n] for s in scores] for n in RECALL_AT},
        "wasted": [s.wasted for s in scores],
        "grounding (file)": [s.grounding_file for s in scores],
        "grounding (line)": [s.grounding_line for s in scores],
        "fidelity": [s.fidelity for s in scores],
        "turns": [float(s.turns) for s in scores],
        "minutes": [s.minutes for s in scores],
    }
    return {name: (mean(values), pstdev(values)) for name, values in columns.items()}


def table(design: str, scores: list[RunScore]) -> str:
    """A plain-text table of mean ± spread per metric."""
    rows = [f"{design}: {len(scores)} run(s)"]
    for name, (average, spread) in summary(scores).items():
        rows.append(f"  {name:<18} {average:8.2f} ± {spread:.2f}")
    return "\n".join(rows)
