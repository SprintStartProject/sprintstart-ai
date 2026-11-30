"""Retries the simulator's and judge's model calls through short network outages.

A benchmark run makes a hundred model calls over twenty minutes; one dropped connection
should cost a few seconds, not the run.
"""

import logging
import time
from collections.abc import Callable, Iterator

from llm.base import (
    ChatResult,
    LLMChatStreamEvent,
    LLMClient,
    LLMStreamEvent,
    Message,
    ToolSpec,
)
from llm.errors import LLMUnavailableError

logger = logging.getLogger(__name__)

DELAYS = (5.0, 15.0, 45.0)


class RetryingLLM:
    """Wraps an LLM client and retries ``chat`` when the backend is unreachable."""

    def __init__(
        self,
        inner: LLMClient,
        delays: tuple[float, ...] = DELAYS,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.inner = inner
        self.delays = delays
        self.sleep = sleep

    @property
    def model_name(self) -> str | None:
        """The wrapped client's model."""
        return self.inner.model_name

    def chat(
        self, messages: list[Message], tools: list[ToolSpec] | None = None
    ) -> ChatResult:
        """The wrapped client's answer, retried after each delay before giving up."""
        for delay in self.delays:
            try:
                return self.inner.chat(messages, tools)
            except LLMUnavailableError as exc:
                logger.warning("Model unreachable, retrying in %.0fs: %s", delay, exc)
                self.sleep(delay)
        return self.inner.chat(messages, tools)

    def chat_stream(
        self, messages: list[Message], tools: list[ToolSpec] | None = None
    ) -> Iterator[LLMChatStreamEvent]:
        """Not used by the benchmark; passed through unchanged."""
        return self.inner.chat_stream(messages, tools)

    def generate(
        self, messages: list[Message], *, temperature: float | None = None
    ) -> str:
        """Not used by the benchmark; passed through unchanged."""
        return self.inner.generate(messages, temperature=temperature)

    def stream(self, messages: list[Message]) -> Iterator[LLMStreamEvent]:
        """Not used by the benchmark; passed through unchanged."""
        return self.inner.stream(messages)

    def embed(self, text: str) -> list[float]:
        """Not used by the benchmark; passed through unchanged."""
        return self.inner.embed(text)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Not used by the benchmark; passed through unchanged."""
        return self.inner.embed_batch(texts)

    def caption_image(self, image_bytes: bytes) -> str:
        """Not used by the benchmark; passed through unchanged."""
        return self.inner.caption_image(image_bytes)
