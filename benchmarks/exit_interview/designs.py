"""Interview designs under test; each runs a whole interview against one person."""

from collections.abc import Callable
from datetime import UTC, datetime
from enum import StrEnum
from typing import Protocol

from benchmarks.exit_interview.backend import PlannedQuestion
from benchmarks.exit_interview.transcript import Turn


class DesignName(StrEnum):
    """The designs the runner knows."""

    B0 = "b0"
    B1 = "b1"
    B2 = "b2"


class Interviewee(Protocol):
    """Whoever answers: the simulator in runs, a stub in tests."""

    def answer(self, question: str) -> str: ...


class Design(Protocol):
    """One way of running an exit interview."""

    name: DesignName

    def run(self, interviewee: Interviewee, budget: int) -> list[Turn]: ...


def ask(interviewee: Interviewee, question: str, files: list[str]) -> tuple[Turn, str]:
    """Asks one question and returns the turn (nothing recorded yet) and the answer."""
    asked_at = datetime.now(UTC)
    answer = interviewee.answer(question)
    turn = Turn(
        question=question,
        answer=answer,
        files=files,
        asked_at=asked_at,
        answered_at=datetime.now(UTC),
    )
    return turn, answer


def phrase(question: PlannedQuestion) -> str:
    """A planned question as it is put to the leaver, with the files it is about."""
    if not question.files:
        return question.text
    return f"{question.text} (Files: {', '.join(question.files)})"


class FixedQuestionList:
    """B0: the backend's planned questions, each asked once, every answer recorded.

    This is the interview planner as it ships today: a list made up front, no follow-up
    questions, no check against what the records already say.
    """

    name = DesignName.B0

    def __init__(self, plan: Callable[[], list[PlannedQuestion]]):
        self.plan = plan

    def run(self, interviewee: Interviewee, budget: int) -> list[Turn]:
        """Asks up to ``budget`` planned questions."""
        turns: list[Turn] = []
        for question in self.plan()[:budget]:
            turn, answer = ask(interviewee, phrase(question), question.files)
            turns.append(turn.model_copy(update={"recorded": answer}))
        return turns
