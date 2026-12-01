"""The five interview tools, as the benchmark's agent design (B2) gets them.

In the product the backend serves these tools; here they call the same AI endpoints
and the backend's risk map directly, and record answers into the transcript.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from benchmarks.exit_interview.backend import RiskFile
from llm.base import ToolCall, ToolSpec

Json = dict[str, Any]
RISK_FILES = 50
PROBE_LIMIT = 40


@dataclass(frozen=True)
class ToolSources:
    """Where the tools get their answers; injected so tests need no services."""

    risk: Callable[[], list[RiskFile]]
    probes: Callable[[list[Json]], list[Json]]
    records: Callable[[list[Json]], list[Json]]
    read_file: Callable[[str], str]
    link: Callable[[str, int], str]


def _spec(
    name: str, description: str, properties: Json, required: list[str]
) -> ToolSpec:
    schema: dict[str, object] = {
        "type": "object",
        "properties": properties,
        "required": required,
    }
    return ToolSpec(name=name, description=description, parameters=schema)


SPECS = [
    _spec(
        "departure_risk",
        "The files only the leaving person knows, riskiest first.",
        {},
        [],
    ),
    _spec(
        "knowledge_probes",
        "Exact lines worth asking about, strongest first, each with an id and a link. "
        "Without paths it scans every file at risk, not only those listed.",
        {"paths": {"type": "array", "items": {"type": "string"}}},
        [],
    ),
    _spec(
        "check_records",
        "Whether the project's records already answer a question about a probe.",
        {"question": {"type": "string"}, "probe_id": {"type": "string"}},
        ["question"],
    ),
    _spec(
        "record_answer",
        "Store an answer the person confirmed, linked to its probe.",
        {
            "probe_id": {"type": "string"},
            "answer": {"type": "string"},
            "confidence": {"type": "string", "enum": ["sure", "think-so", "guess"]},
        },
        ["answer"],
    ),
    _spec("interview_progress", "Probes found, recorded and still open.", {}, []),
]

B1_SPECS = [
    spec for spec in SPECS if spec["name"] in {"departure_risk", "record_answer"}
]
"""B1's tools: the risk map and recording, without probes, records check or progress."""


@dataclass
class InterviewTools:
    """Runs tool calls and remembers probes and recorded answers."""

    sources: ToolSources
    probes: dict[str, Json] = field(default_factory=dict[str, Json])
    recorded: list[str] = field(default_factory=list[str])
    risky_paths: list[str] = field(default_factory=list[str])

    def run(self, call: ToolCall) -> str:
        """The tool's answer as JSON text for the model."""
        handlers: dict[str, Callable[[Json], Json]] = {
            "departure_risk": self._risk,
            "knowledge_probes": self._probes,
            "check_records": self._check,
            "record_answer": self._record,
            "interview_progress": self._progress,
        }
        handler = handlers.get(call.name)
        result = handler(call.arguments) if handler else {"error": "unknown tool"}
        return json.dumps(result, ensure_ascii=False)

    def _risk(self, _: Json) -> Json:
        every = self.sources.risk()
        self.risky_paths = [f.path for f in every]
        files = every[:RISK_FILES]
        return {
            "files": [
                {"path": f.path, "score": round(f.score, 2), "why": f.reasons[:1]}
                for f in files
            ]
        }

    def _probes(self, arguments: Json) -> Json:
        paths = arguments.get("paths") or self.risky_paths or self._all_risky()
        files: list[Json] = []
        unknown: list[str] = []
        for path in paths:
            try:
                content = self.sources.read_file(path)
            except OSError:
                unknown.append(path)
                continue
            files.append({"repository": "payments", "path": path, "content": content})
        found = self.sources.probes(files)[:PROBE_LIMIT] if files else []
        for probe in found:
            probe_id = f"P{len(self.probes) + 1}"
            probe["id"] = probe_id
            probe["link"] = self.sources.link(probe["path"], probe["line"])
            self.probes[probe_id] = probe
        keys = ("id", "path", "line", "excerpt", "reason", "link")
        result: Json = {"probes": [{k: p[k] for k in keys} for p in found]}
        if unknown:
            result["unknown_paths"] = unknown
        return result

    def _all_risky(self) -> list[str]:
        self._risk({})
        return self.risky_paths

    def _check(self, arguments: Json) -> Json:
        probe = self.probes.get(str(arguments.get("probe_id", "")), {})
        item = {"question": str(arguments.get("question", ""))}
        if probe:
            item |= {"path": probe["path"], "excerpt": probe["excerpt"]}
        verdict = self.sources.records([item])[0]
        return {k: verdict.get(k) for k in ("coverage", "answer", "sources")}

    def _record(self, arguments: Json) -> Json:
        answer = str(arguments.get("answer", "")).strip()
        if not answer:
            return {"error": "an answer is required"}
        self.recorded.append(answer)
        return {"recorded": len(self.recorded)}

    def _progress(self, _: Json) -> Json:
        return {"probes": len(self.probes), "recorded": len(self.recorded)}
