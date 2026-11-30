"""Checks whether a project's records already answer interview questions.

An exit interview should not spend the leaver's time on what is written down. Each
question is searched in the project's records; a judge then decides from the excerpts
alone whether they answer it fully, partly or not at all. A question about one line
carries that line as a hint, so documentation about the file ranks first.

A malformed judge answer leaves the questions open: asking once too often is cheaper
than losing knowledge.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass

from corpus.types import RetrievalFilters, ScoredChunk
from insights.interview_prompts import (
    Coverage,
    Excerpt,
    Verdict,
    judge_prompt,
    parse_verdicts,
)
from llm.base import LLMClient
from rag.retriever import retrieve
from store.base import VectorStore

logger = logging.getLogger(__name__)

_CANDIDATES = 40
_DOC_SUFFIXES = (".md", ".markdown", ".rst", ".adoc", ".txt", ".html")
_PER_KIND = 2
_EXCERPT_CHARS = 600
_BATCH = 8


@dataclass(frozen=True)
class RecordQuery:
    """A question to check, and optionally the place it is about.

    ``hint`` is the path and the excerpt of the line, searched along with the question.
    """

    question: str
    hint: str = ""

    @property
    def search_text(self) -> str:
        return f"{self.question} {self.hint}".strip()


@dataclass(frozen=True)
class Records:
    """One project's indexed records, and the model that reads them."""

    llm: LLMClient
    store: VectorStore
    filters: RetrievalFilters

    def excerpts(self, query: str, top_k: int) -> list[Excerpt]:
        """The ``top_k`` best-matching excerpts of the project's records."""
        return [_excerpt(c) for c in self._search(query, top_k)]

    def evidence(self, query: str) -> list[Excerpt]:
        """Excerpts to judge a question by, with room kept for documentation.

        A question that quotes a line of code matches code best, so the document
        that explains the line would never be read. Of a wider search, the best
        documentation and the best code excerpts are kept, a few of each.
        """
        found = self._search(query, _CANDIDATES)
        docs = [c for c in found if _is_documentation(c)][:_PER_KIND]
        rest = [c for c in found if not _is_documentation(c)][:_PER_KIND]
        return [_excerpt(c) for c in [*docs, *rest]]

    def _search(self, query: str, top_k: int) -> list[ScoredChunk]:
        return retrieve(query, self.llm, self.store, top_k=top_k, filters=self.filters)


def _is_documentation(chunk: ScoredChunk) -> bool:
    """Prose written to explain: docs, ADRs, runbooks, pages. Config is not."""
    name = chunk.filename.lower()
    return chunk.kind == "pdf" or name.endswith(_DOC_SUFFIXES)


def _excerpt(chunk: ScoredChunk) -> Excerpt:
    return Excerpt(chunk.filename, chunk.text[:_EXCERPT_CHARS])


def _judge_batch(records: Records, queries: Sequence[RecordQuery]) -> list[Verdict]:
    """One judge call for up to a batch of questions, each with its own evidence."""
    evidence = [records.evidence(q.search_text) for q in queries]
    questions = [q.question for q in queries]
    raw = records.llm.generate(judge_prompt(questions, evidence))
    try:
        return parse_verdicts(raw, len(queries))
    except ValueError as exc:
        logger.warning("Questions left unjudged: %s", exc)
        return [Verdict(Coverage.OPEN, None, ()) for _ in queries]


def check_records(records: Records, queries: Sequence[RecordQuery]) -> list[Verdict]:
    """One verdict per question, in order."""
    verdicts: list[Verdict] = []
    for start in range(0, len(queries), _BATCH):
        verdicts += _judge_batch(records, queries[start : start + _BATCH])
    return verdicts
