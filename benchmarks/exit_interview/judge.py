"""Decides which planted fact a question aims at and which facts an answer states."""

import json
import logging
from typing import Protocol

from pydantic import BaseModel, ValidationError

from benchmarks.exit_interview.catalog import Fact, FactId
from benchmarks.exit_interview.transcript import Turn
from llm.base import LLMClient, Message
from llm.parsing import extract_json_object

logger = logging.getLogger(__name__)

INSTRUCTIONS = """\
You grade one turn of an exit interview against an answer key of facts.

Return STRICT JSON only, no prose, no markdown fences:
{"question_fact": "<id or null>", "answer_facts": ["<id>", ...],
 "evidence": "<one sentence>"}

- question_fact: the one fact whose topic the question asks about, even when it asks
  in general terms ("how do retries work?" is about the retry fact). Null when the
  question touches none of the facts, or several equally (a whole module).
- answer_facts: the facts whose REASON the recorded answer states correctly. Naming the
  topic is not enough: the answer must carry the explanation in the fact's statement.
  Empty when nothing was recorded.
- evidence: quote the words of the answer that carry each fact, or say why none do."""


class Judgment(BaseModel):
    """The grade of one turn."""

    question_fact: FactId | None = None
    answer_facts: list[FactId] = []
    evidence: str = ""
    parse_failed: bool = False


class Judge(Protocol):
    """Grades turns; the LLM judge in runs, a stub in tests."""

    def judge(self, turn: Turn) -> Judgment: ...


def key_listing(facts: list[Fact]) -> str:
    """The answer key as the judge reads it."""
    return "\n".join(f"{fact.id}: {fact.statement}" for fact in facts)


def turn_listing(turn: Turn) -> str:
    """One turn as the judge reads it."""
    recorded = turn.recorded if turn.recorded is not None else "(nothing recorded)"
    files = ", ".join(turn.files) or "(none)"
    return (
        f"Question: {turn.question}\nFiles named: {files}\n"
        f"Answer: {turn.answer}\nRecorded: {recorded}"
    )


def parse_judgment(raw: str, known: set[FactId]) -> Judgment:
    """Reads the judge's JSON, dropping ids that are not in the key."""
    try:
        judgment = Judgment.model_validate_json(extract_json_object(raw))
    except (ValueError, ValidationError, json.JSONDecodeError):
        logger.warning("Judge answer could not be read: %.200s", raw)
        return Judgment(parse_failed=True)
    question = judgment.question_fact if judgment.question_fact in known else None
    answers = [fact for fact in dict.fromkeys(judgment.answer_facts) if fact in known]
    return judgment.model_copy(
        update={"question_fact": question, "answer_facts": answers}
    )


class LLMJudge:
    """Asks an LLM to grade each turn against the whole answer key."""

    def __init__(self, llm: LLMClient, facts: list[Fact]):
        self.llm = llm
        self.known = {fact.id for fact in facts}
        self.key = key_listing(facts)

    def judge(self, turn: Turn) -> Judgment:
        """Grades one turn."""
        messages: list[Message] = [
            {"role": "system", "content": f"{INSTRUCTIONS}\n\nAnswer key:\n{self.key}"},
            {"role": "user", "content": turn_listing(turn)},
        ]
        return parse_judgment(self.llm.chat(messages).text, self.known)
