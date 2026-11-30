"""Calls the AI service's offboarding endpoints for the agent design (B2).

``BENCH_AI_URL`` is the AI service's base URL, default ``http://localhost:8000``.
"""

import os
from dataclasses import dataclass
from typing import Any

import httpx

TIMEOUT = httpx.Timeout(600.0)


@dataclass(frozen=True)
class AiService:
    """Where the AI service runs."""

    url: str

    @staticmethod
    def from_env() -> "AiService":
        return AiService(os.getenv("BENCH_AI_URL", "http://localhost:8000").rstrip("/"))

    def interview_prompt(self) -> str:
        """The system prompt every interviewing agent gets."""
        response = httpx.get(f"{self.url}/api/v1/offboarding/interview-prompt")
        response.raise_for_status()
        return str(response.json()["prompt"])

    def post(self, endpoint: str, body: dict[str, Any]) -> dict[str, Any]:
        """POSTs to ``/api/v1/offboarding/<endpoint>`` and returns the JSON answer."""
        response = httpx.post(
            f"{self.url}/api/v1/offboarding/{endpoint}", json=body, timeout=TIMEOUT
        )
        response.raise_for_status()
        result: dict[str, Any] = response.json()
        return result
