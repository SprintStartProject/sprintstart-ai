"""B2: an agent runs the interview with the interview prompt and the five tools.

The model's questions are put to the simulated leaver; its tool calls are answered
by :class:`InterviewTools`. A message that asks nothing ("Recording that now.") gets
a nod and is not counted as a question; three in a row end the interview. An empty
message gets the same nod but does not count towards the end: some models send one
before a tool call. An answer the
model records belongs to the turn just before it, where the person confirmed it.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass

from benchmarks.exit_interview.agent_tools import SPECS, InterviewTools
from benchmarks.exit_interview.designs import DesignName, Interviewee, ask
from benchmarks.exit_interview.transcript import Turn
from llm.base import LLMClient, Message, ToolCall

OPENING = "Hi, I'm ready for the handover interview. I have about an hour."
STEPS_PER_QUESTION = 4
NOD = "Sure. What's your next question?"
WRAP_UP = 3
logger = logging.getLogger(__name__)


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

    def statement_round(self, text: str) -> None:
        """A message that asks nothing: the leaver nods, and no question is counted."""
        logger.info("Agent statement: %.200s", text)
        self.messages.append({"role": "assistant", "content": text})
        self.messages.append({"role": "user", "content": NOD})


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
        statements = 0
        for _ in range(budget * STEPS_PER_QUESTION):
            if len(talk.turns) >= budget or statements >= WRAP_UP:
                break
            result = self.llm.chat(talk.messages, SPECS)
            if result.tool_calls:
                talk.tool_round(result.text, result.tool_calls, tools)
            elif "?" in result.text:
                statements = 0
                talk.question_round(result.text.strip(), interviewee)
            else:
                statements += bool(result.text.strip())
                talk.statement_round(result.text.strip())
        return talk.turns
