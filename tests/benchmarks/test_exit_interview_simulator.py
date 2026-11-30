from benchmarks.exit_interview.catalog import (
    FactId,
    PersonaKey,
    facts_held_by,
    load_facts,
    load_personas,
)
from benchmarks.exit_interview.simulator import Simulator
from llm.base import ChatResult, Message, ToolSpec
from tests.stubs.llm import StubLLMClient

RATE_LIMIT = load_facts()[FactId("F01")].statement
RETRIES = load_facts()[FactId("F19")].statement


class RecordingLLM(StubLLMClient):
    def __init__(self) -> None:
        super().__init__(generate_response="It's a Paynova thing.")
        self.seen: list[list[Message]] = []

    def chat(
        self, messages: list[Message], tools: list[ToolSpec] | None = None
    ) -> ChatResult:
        self.seen.append(list(messages))
        return super().chat(messages, tools)


def hiro(with_memory: bool = False) -> tuple[Simulator, RecordingLLM]:
    llm = RecordingLLM()
    persona = load_personas()[PersonaKey("hiro")]
    return Simulator(llm, persona, facts_held_by(persona, with_memory)), llm


def system_of(llm: RecordingLLM) -> str:
    return llm.seen[-1][0]["content"]


def test_a_vague_question_reaches_the_model_without_any_reason():
    simulator, llm = hiro()

    simulator.answer("What should we know about the SettlementEngine?")

    assert RATE_LIMIT not in system_of(llm)
    assert "chunks of 37 lines" in system_of(llm)


def test_a_question_naming_the_value_unlocks_its_reason_only():
    simulator, llm = hiro()

    simulator.answer("Why does settlement chunk at 37?")

    assert RATE_LIMIT in system_of(llm)
    assert RETRIES not in system_of(llm)


def test_an_unlocked_reason_stays_unlocked():
    simulator, llm = hiro()

    simulator.answer("Why 37?")
    simulator.answer("Anything else?")

    assert RATE_LIMIT in system_of(llm)


def test_a_number_inside_another_number_unlocks_nothing():
    simulator, llm = hiro()

    simulator.answer("What happens on line 374?")

    assert RATE_LIMIT not in system_of(llm)


def test_memory_facts_are_known_only_when_the_memory_is_shared():
    without, llm_without = hiro(with_memory=False)
    with_memory, llm_with = hiro(with_memory=True)

    without.answer("What about DST?")
    with_memory.answer("What about DST?")

    dst = load_facts()[FactId("M01")].statement
    assert dst not in system_of(llm_without)
    assert dst in system_of(llm_with)


def test_the_simulator_remembers_the_conversation():
    simulator, llm = hiro()

    first = simulator.answer("Why 37?")
    simulator.answer("And above that?")

    assert first == "It's a Paynova thing."
    roles = [message["role"] for message in llm.seen[-1]]
    assert roles == ["system", "user", "assistant", "user"]
