"""Calls the AI service's offboarding endpoints for the agent design (B2).

``BENCH_AI_URL`` is the AI service's base URL, default ``http://localhost:8000``.
"""

import os
from dataclasses import dataclass
from typing import Any

import httpx

from benchmarks.exit_interview.retrying import with_retries

TIMEOUT = httpx.Timeout(600.0)
SERVICE_UNAVAILABLE = 503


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
        """POSTs to ``/api/v1/offboarding/<endpoint>`` and returns the JSON answer.

        A 503 (the service's model was unreachable) or a dropped connection is retried.
        """
        url = f"{self.url}/api/v1/offboarding/{endpoint}"

        def send() -> dict[str, Any]:
            response = httpx.post(url, json=body, timeout=TIMEOUT)
            response.raise_for_status()
            result: dict[str, Any] = response.json()
            return result

        return with_retries(send, transient)


def transient(exc: Exception) -> bool:
    """Whether a failed call is worth repeating: no connection, or a 503."""
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == SERVICE_UNAVAILABLE
    return isinstance(exc, httpx.TransportError)
