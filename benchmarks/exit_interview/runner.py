"""Runs an interview design against a simulated leaver, then judges and scores the runs.

Usage::

    PYTHONPATH=src uv run python -m benchmarks.exit_interview.runner --design b0

The simulator and the judge use the LLM configured for the AI service (``.env``). The
backend settings are described in :mod:`benchmarks.exit_interview.backend`. Transcripts
and judgments land in ``--out`` (default ``benchmarks/exit_interview/runs``).
"""

import argparse
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from api.dependencies import get_llm
from benchmarks.exit_interview import b1_prompt, backend
from benchmarks.exit_interview.agent_design import AgentInterview
from benchmarks.exit_interview.agent_tools import B1_SPECS, InterviewTools, ToolSources
from benchmarks.exit_interview.ai_service import AiService
from benchmarks.exit_interview.catalog import (
    PROJECT,
    PersonaKey,
    facts_held_by,
    load_facts,
    load_personas,
)
from benchmarks.exit_interview.designs import Design, DesignName, FixedQuestionList
from benchmarks.exit_interview.judge import Judge, Judgment, LLMJudge, unlocked_only
from benchmarks.exit_interview.packet_score import (
    PacketScore,
    packet_table,
    score_packets,
)
from benchmarks.exit_interview.retrying import RetryingLLM
from benchmarks.exit_interview.score import RunScore, Scope, score_run, table
from benchmarks.exit_interview.simulator import Simulator
from benchmarks.exit_interview.transcript import Transcript, save
from llm.base import LLMClient

PLAN_LIMIT = 12
RISK_LIMIT = 200


@dataclass(frozen=True)
class RunConfig:
    """What to run, against whom, and where to put the results."""

    design: DesignName
    persona: PersonaKey
    runs: int
    first_run: int
    budget: int
    with_memory: bool
    out: Path


def parse_args(argv: list[str] | None = None) -> RunConfig:
    """Reads the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--design", choices=[d.value for d in DesignName], required=True
    )
    parser.add_argument("--persona", default="hiro")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument(
        "--first-run", type=int, default=1, help="number of the first run, to add runs"
    )
    parser.add_argument("--budget", type=int, default=50)
    parser.add_argument("--with-memory", action="store_true")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "runs")
    args = parser.parse_args(argv)
    return RunConfig(
        design=DesignName(args.design),
        persona=PersonaKey(args.persona),
        runs=args.runs,
        first_run=args.first_run,
        budget=args.budget,
        with_memory=args.with_memory,
        out=args.out,
    )


def design_for(config: RunConfig, llm: LLMClient) -> Design:
    """The design under test, wired to the backend and the AI service."""
    settings = backend.BackendSettings.from_env()
    email = load_personas()[config.persona].email
    if config.design is DesignName.B2:
        ai = AiService.from_env()
        sources = tool_sources(settings, ai, email)
        return AgentInterview(
            llm, ai.interview_prompt(), lambda: InterviewTools(sources)
        )
    if config.design is DesignName.B1:
        sources = tool_sources(settings, AiService.from_env(), email)
        return AgentInterview(
            llm,
            b1_prompt.PROMPT,
            lambda: InterviewTools(sources),
            specs=B1_SPECS,
            name=DesignName.B1,
        )
    return FixedQuestionList(
        lambda: backend.interview_plan(settings, email, PLAN_LIMIT).questions
    )


def tool_sources(
    settings: backend.BackendSettings, ai: AiService, email: str
) -> ToolSources:
    """The agent's tools, answered by the backend, the AI service and the project."""
    repo = os.getenv("BENCH_REPO_URL", "https://github.com/payments-bench/payments")
    return ToolSources(
        risk=lambda: backend.risk_map(settings, email, RISK_LIMIT).files,
        probes=lambda files: ai.post("knowledge-probes", {"files": files})["probes"],
        records=lambda items: ai.post(
            "records-check", {"projectId": settings.project, "items": items}
        )["verdicts"],
        read_file=lambda path: (PROJECT / path).read_text(encoding="utf-8"),
        link=lambda path, line: f"{repo}/blob/main/{path}#L{line}",
    )


def scope_for(config: RunConfig) -> Scope:
    """The facts the persona of this run could have told."""
    persona = load_personas()[config.persona]
    tellable = facts_held_by(persona, config.with_memory)
    return Scope(tellable={f.id: f for f in tellable}, all_facts=load_facts())


def interview(
    config: RunConfig, design: Design, llm: LLMClient, run: int
) -> Transcript:
    """One interview run with a fresh simulator."""
    persona = load_personas()[config.persona]
    facts = facts_held_by(persona, config.with_memory)
    turns = design.run(Simulator(llm, persona, facts), config.budget)
    return Transcript(design=design.name, persona=config.persona, run=run, turns=turns)


def judge_and_save(transcript: Transcript, judge: Judge, out: Path) -> list[Judgment]:
    """Judges every turn and stores transcript and judgments side by side."""
    raw = [judge.judge(turn) for turn in transcript.turns]
    judgments = unlocked_only(transcript.turns, raw, load_facts())
    path = save(transcript, out)
    dumped = [j.model_dump(mode="json") for j in judgments]
    judged = path.with_suffix(".judgments.json")
    judged.write_text(json.dumps(dumped, indent=2), encoding="utf-8")
    return judgments


def main(argv: list[str] | None = None) -> None:
    """Runs, judges and scores, then prints the table."""
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    load_dotenv()
    config = parse_args(argv)
    llm = RetryingLLM(get_llm())
    design = design_for(config, llm)
    scope = scope_for(config)
    judge = LLMJudge(llm, list(load_facts().values()))
    scores: list[RunScore] = []
    packet_scores: list[PacketScore] = []
    for run in range(config.first_run, config.first_run + config.runs):
        transcript = interview(config, design, llm, run)
        judgments = judge_and_save(transcript, judge, config.out)
        scores.append(score_run(transcript, judgments, scope))
        print(f"run {run}: {scores[-1].model_dump_json()}")
        packet_scores.append(score_packets(transcript, judgments, scope))
    print(table(config.design.value, scores))
    if any(s.packets for s in packet_scores):
        print(packet_table(config.design.value, packet_scores))


if __name__ == "__main__":
    main()
