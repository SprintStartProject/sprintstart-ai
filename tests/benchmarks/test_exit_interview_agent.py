import json
from dataclasses import replace

from benchmarks.exit_interview.agent_design import REMINDER, AgentInterview
from benchmarks.exit_interview.agent_tools import (
    B1_SPECS,
    SPECS,
    InterviewTools,
    ToolSources,
)
from benchmarks.exit_interview.b1_prompt import PROMPT
from benchmarks.exit_interview.backend import RiskFile
from benchmarks.exit_interview.designs import DesignName
from llm.base import ChatResult, Message, ToolCall, ToolSpec
from tests.stubs.llm import StubLLMClient

PROBE = {
    "path": "Settle.kt",
    "line": 74,
    "excerpt": "if (n > 37)",
    "reason": "the literal 37",
    "kind": "magic_number",
    "strength": 0.65,
}


class Sources:
    def __init__(self) -> None:
        self.probe_files: list[list[dict[str, object]]] = []
        self.record_items: list[list[dict[str, object]]] = []

    def build(self) -> ToolSources:
        return ToolSources(
            risk=lambda: [RiskFile(path="Settle.kt", score=0.9, reasons=["only Hiro"])],
            probes=self.probes,
            records=self.records,
            read_file=lambda path: f"content of {path}",
            link=lambda path, line: f"https://repo/{path}#L{line}",
        )

    def probes(self, files: list[dict[str, object]]) -> list[dict[str, object]]:
        self.probe_files.append(files)
        return [dict(PROBE)]

    def records(self, items: list[dict[str, object]]) -> list[dict[str, object]]:
        self.record_items.append(items)
        return [{"coverage": "open", "answer": None, "sources": []}]


def call(name: str, **arguments: object) -> ToolCall:
    return ToolCall(id=f"c-{name}", name=name, arguments=dict(arguments))


def run(tools: InterviewTools, name: str, **arguments: object) -> dict[str, object]:
    return json.loads(tools.run(call(name, **arguments)))


def test_probes_come_from_the_risky_files_with_ids_and_links() -> None:
    sources = Sources()
    tools = InterviewTools(sources.build())

    run(tools, "departure_risk")
    result = run(tools, "knowledge_probes")

    assert sources.probe_files[0][0]["content"] == "content of Settle.kt"
    assert result["probes"] == [
        {
            "id": "P1",
            "path": "Settle.kt",
            "line": 74,
            "excerpt": "if (n > 37)",
            "reason": "the literal 37",
            "link": "https://repo/Settle.kt#L74",
        }
    ]


def test_a_records_check_about_a_probe_carries_its_line() -> None:
    sources = Sources()
    tools = InterviewTools(sources.build())
    run(tools, "knowledge_probes")

    result = run(tools, "check_records", question="Why 37?", probe_id="P1")

    assert sources.record_items[0] == [
        {"question": "Why 37?", "path": "Settle.kt", "excerpt": "if (n > 37)"}
    ]
    assert result == {"coverage": "open", "answer": None, "sources": []}


def test_a_path_that_does_not_exist_is_named_not_a_crash() -> None:
    def read_file(path: str) -> str:
        if path == "Gone.kt":
            raise FileNotFoundError(path)
        return f"content of {path}"

    sources = Sources()
    tools = InterviewTools(replace(sources.build(), read_file=read_file))

    result = run(tools, "knowledge_probes", paths=["Gone.kt", "Settle.kt"])

    assert [f["path"] for f in sources.probe_files[0]] == ["Settle.kt"]
    assert result["unknown_paths"] == ["Gone.kt"]


def test_recording_needs_an_answer_and_is_counted() -> None:
    tools = InterviewTools(Sources().build())

    assert run(tools, "record_answer", answer=" ") == {"error": "an answer is required"}
    assert run(tools, "record_answer", answer="Paynova's limit.") == {"recorded": 1}
    assert run(tools, "interview_progress") == {"probes": 0, "recorded": 1}


def test_an_unknown_tool_is_an_error_not_a_crash() -> None:
    tools = InterviewTools(Sources().build())

    assert run(tools, "delete_everything") == {"error": "unknown tool"}


def test_every_tool_has_a_spec() -> None:
    assert [spec["name"] for spec in SPECS] == [
        "departure_risk",
        "knowledge_probes",
        "check_records",
        "record_answer",
        "interview_progress",
    ]


class Script(StubLLMClient):
    def __init__(self, results: list[ChatResult]) -> None:
        super().__init__()
        self.results = results

    def chat(
        self, messages: list[Message], tools: list[ToolSpec] | None = None
    ) -> ChatResult:
        return self.results.pop(0) if self.results else ChatResult(text="Thanks, done.")


class Leaver:
    def __init__(self) -> None:
        self.asked: list[str] = []

    def answer(self, question: str) -> str:
        self.asked.append(question)
        return "It's Paynova's rate limit." if "37" in question else "Yes."


def test_the_agent_asks_records_and_files_the_answer_on_the_confirmed_turn() -> None:
    script = Script(
        [
            ChatResult(text="", tool_calls=[call("knowledge_probes")]),
            ChatResult(text="Settle.kt line 74: why 37?"),
            ChatResult(text="So it is Paynova's rate limit. Is that right?"),
            ChatResult(
                text="", tool_calls=[call("record_answer", answer="Paynova limit")]
            ),
        ]
    )
    leaver = Leaver()
    design = AgentInterview(script, "prompt", lambda: InterviewTools(Sources().build()))

    turns = design.run(leaver, budget=10)

    assert leaver.asked == [
        "Settle.kt line 74: why 37?",
        "So it is Paynova's rate limit. Is that right?",
    ]
    assert [t.recorded for t in turns] == [None, "Paynova limit"]


def test_the_agent_stops_at_the_budget() -> None:
    script = Script([ChatResult(text=f"Question {n}?") for n in range(10)])

    turns = AgentInterview(
        script, "prompt", lambda: InterviewTools(Sources().build())
    ).run(Leaver(), budget=3)

    assert len(turns) == 3


def test_one_statement_gets_a_nod_and_three_end_the_interview() -> None:
    script = Script(
        [
            ChatResult(text="Recording that now."),
            ChatResult(text="Next: why 37?"),
            ChatResult(text="That's all."),
            ChatResult(text="Here is the summary."),
            ChatResult(text="Thanks for your time."),
            ChatResult(text="Never asked?"),
        ]
    )
    leaver = Leaver()

    turns = AgentInterview(
        script, "prompt", lambda: InterviewTools(Sources().build())
    ).run(leaver, budget=10)

    assert leaver.asked == ["Next: why 37?"]
    assert len(turns) == 1


class Recording(Script):
    def __init__(self, results: list[ChatResult]) -> None:
        super().__init__(results)
        self.seen: list[list[Message]] = []
        self.offered: list[list[ToolSpec] | None] = []

    def chat(
        self, messages: list[Message], tools: list[ToolSpec] | None = None
    ) -> ChatResult:
        self.seen.append(list(messages))
        self.offered.append(tools)
        return super().chat(messages, tools)


def test_empty_messages_do_not_end_the_interview() -> None:
    script = Script(
        [
            ChatResult(text=""),
            ChatResult(text=" "),
            ChatResult(text=""),
            ChatResult(text="Why 37?"),
        ]
    )
    leaver = Leaver()

    AgentInterview(script, "prompt", lambda: InterviewTools(Sources().build())).run(
        leaver, budget=10
    )

    assert leaver.asked == ["Why 37?"]


def test_empty_messages_stay_out_of_the_conversation() -> None:
    script = Recording([ChatResult(text=""), ChatResult(text="Why 37?")])

    AgentInterview(script, "prompt", lambda: InterviewTools(Sources().build())).run(
        Leaver(), budget=1
    )

    assert script.seen[1] == script.seen[0]


def test_two_empty_messages_in_a_row_bring_a_reminder() -> None:
    script = Recording(
        [ChatResult(text=""), ChatResult(text=""), ChatResult(text="Why 37?")]
    )

    AgentInterview(script, "prompt", lambda: InterviewTools(Sources().build())).run(
        Leaver(), budget=1
    )

    added = script.seen[2][len(script.seen[0]) :]
    assert added == [{"role": "user", "content": REMINDER}]


def test_the_agent_sees_the_riskiest_files_but_probes_scan_them_all() -> None:
    sources = Sources()
    many = [RiskFile(path=f"F{n}.kt", score=1 - n / 100, reasons=[]) for n in range(60)]
    tools = InterviewTools(replace(sources.build(), risk=lambda: many))

    shown = run(tools, "departure_risk")
    run(tools, "knowledge_probes")

    assert len(shown["files"]) == 50
    assert len(sources.probe_files[0]) == 60


def test_b1_offers_only_the_risk_map_and_recording() -> None:
    script = Recording([ChatResult(text="Why 37?")])
    design = AgentInterview(
        script,
        PROMPT,
        lambda: InterviewTools(Sources().build()),
        specs=B1_SPECS,
        name=DesignName.B1,
    )

    design.run(Leaver(), budget=1)

    assert design.name is DesignName.B1
    assert [spec["name"] for spec in script.offered[0] or []] == [
        "departure_risk",
        "record_answer",
    ]


def test_b1_prompt_names_no_tool_it_does_not_have() -> None:
    offered = {spec["name"] for spec in B1_SPECS}
    missing = {spec["name"] for spec in SPECS} - offered

    assert all(f"`{name}`" in PROMPT for name in offered)
    assert not any(name in PROMPT for name in missing)
