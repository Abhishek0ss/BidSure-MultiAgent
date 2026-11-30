from datetime import datetime, timezone
import logging
import time
from typing import Any

from agents.contracts import AgentResult
from agents.internal.monitoring import log_event, sanitize_text


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


class BaseAgent:
    """Stateless base class providing timing, error capture, and AgentResult formatting."""

    name: str = "BaseAgent"
    responsibility: str = ""

    def _execute(self, inputs: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
        """Run agent-specific logic and return (output, evidence_references, status)."""
        raise NotImplementedError

    def run(self, inputs: dict[str, Any]) -> AgentResult:
        """Execute the agent on inputs and return a standardized AgentResult."""
        started_at = utc_now_iso()
        t0 = time.perf_counter()
        workflow_id = str(inputs.get("tender_name") or "") or None
        log_event(
            "agent_started",
            agent=self.name,
            operation="run",
            status="started",
            workflow_id=workflow_id,
        )

        error_type: str | None = None
        try:
            output, evidence_references, status = self._execute(inputs)
            errors: list[str] = []
        except Exception as exc:
            output = {}
            evidence_references = []
            status = "failed"
            error_type = type(exc).__name__
            errors = [f"{error_type}: {exc}"]

        finished_at = utc_now_iso()
        duration_ms = round((time.perf_counter() - t0) * 1000, 3)

        log_event(
            "agent_failed" if status == "failed" else "agent_completed",
            level=logging.ERROR if status == "failed" else logging.INFO,
            agent=self.name,
            operation="run",
            status=status,
            duration_ms=duration_ms,
            error_type=error_type,
            workflow_id=workflow_id,
            error_summary=sanitize_text(errors[0]) if errors else None,
        )

        return AgentResult(
            agent_name=self.name,
            responsibility=self.responsibility,
            status=status,
            inputs=inputs,
            output=output,
            evidence_references=evidence_references,
            errors=errors,
            metadata={
                "started_at": started_at,
                "finished_at": finished_at,
                "duration_ms": duration_ms,
            },
        )
