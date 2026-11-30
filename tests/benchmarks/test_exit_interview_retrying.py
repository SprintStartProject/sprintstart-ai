import pytest

from benchmarks.exit_interview.retrying import RetryingLLM
from llm.base import ChatResult, Message, ToolSpec
from llm.errors import LLMUnavailableError
from tests.stubs.llm import StubLLMClient


class FlakyLLM(StubLLMClient):
    def __init__(self, failures: int) -> None:
        super().__init__(generate_response="ok")
        self.failures = failures
        self.calls = 0

    def chat(
        self, messages: list[Message], tools: list[ToolSpec] | None = None
    ) -> ChatResult:
        self.calls += 1
        if self.calls <= self.failures:
            raise LLMUnavailableError("connection error")
        return super().chat(messages, tools)


def test_a_dropped_connection_is_retried():
    flaky = FlakyLLM(failures=2)
    slept: list[float] = []
    llm = RetryingLLM(flaky, delays=(1.0, 2.0, 3.0), sleep=slept.append)

    assert llm.chat([]).text == "ok"
    assert slept == [1.0, 2.0]


def test_it_gives_up_after_the_last_delay():
    llm = RetryingLLM(FlakyLLM(failures=9), delays=(1.0,), sleep=lambda _: None)

    with pytest.raises(LLMUnavailableError):
        llm.chat([])
