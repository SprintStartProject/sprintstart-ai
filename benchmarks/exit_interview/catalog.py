"""The benchmark's answer key and people, from ``facts.yaml`` and ``personas.yaml``."""

import re
from enum import StrEnum
from functools import cache
from pathlib import Path
from typing import NewType

import yaml
from pydantic import BaseModel

HERE = Path(__file__).parent
PROJECT = HERE / "project"

FactId = NewType("FactId", str)
PersonaKey = NewType("PersonaKey", str)


class FactKind(StrEnum):
    """Where a fact can be found, which decides how it is scored."""

    HIDDEN = "hidden"
    DECOY = "decoy"
    NO_TRACE = "no_trace"
    AGENT_MEMORY = "agent_memory"


class Trace(BaseModel):
    """Where a fact shows in the project: a line of a file, or a commit subject."""

    path: str | None = None
    match: str | None = None
    commit: str | None = None


class LineSpan(BaseModel):
    """A file and an inclusive range of its lines."""

    path: str
    first: int
    last: int

    def covers(self, line: int, slack: int) -> bool:
        """Whether ``line`` lies in the span, give or take ``slack`` lines."""
        return self.first - slack <= line <= self.last + slack


class Fact(BaseModel):
    """One planted piece of knowledge and who holds it."""

    id: FactId
    kind: FactKind
    statement: str
    topic: str
    unlock: list[str]
    holders: list[PersonaKey]
    trace: Trace | None = None
    documented_in: str | None = None

    def unlocked_by(self, question: str) -> bool:
        """Whether a question names this fact specifically enough to get its reason."""
        return any(_mentions(question, term) for term in self.unlock)

    @property
    def counts_for_recall(self) -> bool:
        """Whether a good interview should get this fact out of someone."""
        return self.kind is not FactKind.DECOY


def _mentions(text: str, term: str) -> bool:
    """Whether ``text`` contains ``term`` as a whole word or phrase, ignoring case."""
    start = r"\b" if term[:1].isalnum() else ""
    end = r"\b" if term[-1:].isalnum() else ""
    pattern = start + re.escape(term) + end
    return re.search(pattern, text, re.IGNORECASE) is not None


class Persona(BaseModel):
    """A simulated person: who they are, how they talk and what they know."""

    name: str
    email: str
    github: str
    role: str
    style: str
    knows: list[FactId]
    memory: str = ""
    memory_facts: list[FactId] = []


class _FactFile(BaseModel):
    facts: list[Fact]


class _PersonaFile(BaseModel):
    personas: dict[PersonaKey, Persona]


@cache
def load_facts() -> dict[FactId, Fact]:
    """Every fact of the answer key, by id."""
    raw = yaml.safe_load((HERE / "facts.yaml").read_text(encoding="utf-8"))
    return {fact.id: fact for fact in _FactFile.model_validate(raw).facts}


@cache
def load_personas() -> dict[PersonaKey, Persona]:
    """Every simulated person, by key."""
    raw = yaml.safe_load((HERE / "personas.yaml").read_text(encoding="utf-8"))
    return _PersonaFile.model_validate(raw).personas


def line_span(fact: Fact) -> LineSpan | None:
    """The lines a fact's trace points at, or None when it has no file trace."""
    trace = fact.trace
    if trace is None or trace.path is None or trace.match is None:
        return None
    lines = (PROJECT / trace.path).read_text(encoding="utf-8").splitlines()
    hits = [number for number, line in enumerate(lines, 1) if trace.match in line]
    if len(hits) != 1:
        raise ValueError(f"{fact.id}: trace matches {len(hits)} lines, not one")
    return LineSpan(path=trace.path, first=hits[0], last=hits[0])


def facts_held_by(persona: Persona, with_memory: bool) -> list[Fact]:
    """The facts a persona can tell, with or without their agent memory."""
    facts = load_facts()
    ids = [*persona.knows, *(persona.memory_facts if with_memory else [])]
    return [facts[fact_id] for fact_id in ids]
