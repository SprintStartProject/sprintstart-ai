"""What an interview run leaves behind: its turns, written as one JSON file per run."""

from datetime import datetime
from pathlib import Path

from pydantic import BaseModel

from benchmarks.exit_interview.packets import Packet


class Turn(BaseModel):
    """One question to the simulated leaver and what came back.

    ``recorded`` is what the interview stored as knowledge from this turn, or None
    when it stored nothing (a follow-up, a skipped probe). ``packet`` is the same
    knowledge as a structured packet, for designs that record packets.
    """

    question: str
    answer: str
    files: list[str] = []
    link: str | None = None
    recorded: str | None = None
    packet: Packet | None = None
    asked_at: datetime
    answered_at: datetime


class Transcript(BaseModel):
    """A whole interview run."""

    design: str
    persona: str
    run: int
    turns: list[Turn]

    @property
    def minutes(self) -> float:
        """Wall-clock minutes from the first question to the last answer."""
        if not self.turns:
            return 0.0
        span = self.turns[-1].answered_at - self.turns[0].asked_at
        return span.total_seconds() / 60


def save(transcript: Transcript, directory: Path) -> Path:
    """Writes a transcript as ``<design>-<persona>-<run>.json`` and returns the path."""
    directory.mkdir(parents=True, exist_ok=True)
    name = f"{transcript.design}-{transcript.persona}-{transcript.run}.json"
    path = directory / name
    path.write_text(transcript.model_dump_json(indent=2), encoding="utf-8")
    return path


def load(path: Path) -> Transcript:
    """Reads a transcript written by :func:`save`."""
    return Transcript.model_validate_json(path.read_text(encoding="utf-8"))
