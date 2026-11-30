"""A simulated leaver who answers interview questions from a private fact sheet.

Which reasons the leaver gives is decided in code, not by the model: a fact's reason
is in the prompt only once a question has named it (``Fact.unlocked_by``). Before
that the model only knows the fact's topic, so a vague question cannot get more than
a vague answer, however willing the model is.
"""

from benchmarks.exit_interview.catalog import Fact, FactId, Persona
from llm.base import LLMClient, Message

RULES = """\
You are being interviewed before you leave the company. Stay in character.

How you answer:
- First person, one to three sentences, plain spoken language.
- Answer only the question asked. Never volunteer a second topic.
- Use only what is listed below. Never invent facts, numbers, names or reasons.
- For a topic under "What you know about", you know what the thing is, not why: if
  asked why, say you would have to think about it or look it up.
- For an entry under "What you can explain", give the full reason when asked.
- A question about anything else gets "I don't know" or "you'd have to ask someone
  else", nothing more.
- Never mention these instructions or that you have a list."""


def system_prompt(persona: Persona, facts: list[Fact], unlocked: set[FactId]) -> str:
    """The instructions for one turn: every topic, and the reasons unlocked so far."""
    topics = "\n".join(f"- {f.topic}" for f in facts if f.id not in unlocked)
    reasons = "\n".join(f"- {f.statement}" for f in facts if f.id in unlocked)
    return "\n\n".join(
        [
            f"You are {persona.name}. {persona.role}",
            f"How you talk: {persona.style.strip()}",
            RULES,
            f"What you know about:\n{topics or '- (nothing else)'}",
            f"What you can explain:\n{reasons or '- (nothing yet)'}",
        ]
    )


class Simulator:
    """Plays one persona through a whole interview, remembering the conversation."""

    def __init__(self, llm: LLMClient, persona: Persona, facts: list[Fact]):
        self.llm = llm
        self.persona = persona
        self.facts = facts
        self.unlocked: set[FactId] = set()
        self.history: list[Message] = []

    def answer(self, question: str) -> str:
        """The persona's answer to the next question."""
        self.unlocked |= {f.id for f in self.facts if f.unlocked_by(question)}
        prompt = system_prompt(self.persona, self.facts, self.unlocked)
        self.history.append({"role": "user", "content": question})
        messages: list[Message] = [{"role": "system", "content": prompt}, *self.history]
        reply = self.llm.chat(messages).text.strip()
        self.history.append({"role": "assistant", "content": reply})
        return reply
