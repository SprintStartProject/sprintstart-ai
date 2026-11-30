"""B2: an agent runs the interview with the interview prompt and the five tools.

The model's text messages are put to the simulated leaver; its tool calls are answered
by :class:`InterviewTools`. An answer it records belongs to the turn just before it,
which is where the person confirmed it.
"""

from collections.abc import Callable
from dataclasses import dataclass

from benchmarks.exit_interview.agent_tools import SPECS, InterviewTools
from benchmarks.exit_interview.designs import DesignName, Interviewee, ask
from benchmarks.exit_interview.transcript import Turn
from llm.base import LLMClient, Message, ToolCall

OPENING = "Hi, I'm ready for the handover interview. I have about an hour."
STEPS_PER_QUESTION = 4


@dataclass
class _Conversation:
    """The agent's messages and the interview's turns so far."""

    messages: list[Message]
    turns: list[Turn]

    def tool_round(
        self, text: str, calls: list[ToolCall], tools: InterviewTools
    ) -> None:
        """Runs the model's tool calls and files what they recorded on the last turn."""
        self.messages.append(
            {"role": "assistant", "content": text, "tool_calls": calls}
        )
        before = len(tools.recorded)
        for call in calls:
            result = tools.run(call)
            self.messages.append(
                {
                    "role": "tool",
                    "content": result,
                    "tool_call_id": call.id,
                    "name": call.name,
                }
            )
        new = tools.recorded[before:]
        if new and self.turns:
            last = self.turns[-1]
            kept = "\n".join([*filter(None, [last.recorded]), *new])
            self.turns[-1] = last.model_copy(update={"recorded": kept})

    def question_round(self, question: str, interviewee: Interviewee) -> None:
        """Puts the model's message to the leaver and appends the reply."""
        turn, answer = ask(interviewee, question, [])
        self.turns.append(turn)
        self.messages.append({"role": "assistant", "content": question})
        self.messages.append({"role": "user", "content": answer})


class AgentInterview:
    """B2: the interview prompt and its tools, driven by a tool-calling model."""

    name = DesignName.B2

    def __init__(
        self, llm: LLMClient, prompt: str, tools: Callable[[], InterviewTools]
    ) -> None:
        self.llm = llm
        self.prompt = prompt
        self.tools = tools

    def run(self, interviewee: Interviewee, budget: int) -> list[Turn]:
        """Interviews until ``budget`` questions are asked or the agent wraps up."""
        tools = self.tools()
        talk = _Conversation(
            [
                {"role": "system", "content": self.prompt},
                {"role": "user", "content": OPENING},
            ],
            [],
        )
        for _ in range(budget * STEPS_PER_QUESTION):
            if len(talk.turns) >= budget:
                break
            result = self.llm.chat(talk.messages, SPECS)
            if result.tool_calls:
                talk.tool_round(result.text, result.tool_calls, tools)
            elif "?" in result.text:
                talk.question_round(result.text.strip(), interviewee)
            else:
                break
        return talk.turns
