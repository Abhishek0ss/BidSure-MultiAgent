from dataclasses import dataclass, field
from typing import Any


@dataclass
class AgentResult:
    """Standardized execution record produced by every BidSure agent."""

    agent_name: str
    responsibility: str
    status: str  # "completed" | "failed" | "skipped" | "requires_review"
    inputs: dict[str, Any]
    output: dict[str, Any]
    evidence_references: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a shallow dictionary representation of this agent result."""
        return {
            "agent_name": self.agent_name,
            "responsibility": self.responsibility,
            "status": self.status,
            "inputs": self.inputs,
            "output": self.output,
            "evidence_references": self.evidence_references,
            "errors": self.errors,
            "metadata": self.metadata,
        }


@dataclass
class WorkflowState:
    """In-memory shared workflow state retained across Streamlit reruns for one tender."""

    tender_id: str
    tender_requirements: dict[str, Any] = field(default_factory=dict)
    vendor_documents: dict[str, dict[str, Any]] = field(default_factory=dict)
    compliance_results: dict[str, dict[str, Any]] = field(default_factory=dict)
    matrix_rows: list[dict[str, Any]] = field(default_factory=list)
    evidence_references: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    agent_results: dict[str, dict[str, Any]] = field(default_factory=dict)
    execution_status: dict[str, str] = field(default_factory=dict)
    errors: list[dict[str, Any]] = field(default_factory=list)
    timestamps: dict[str, str] = field(default_factory=dict)

    def clear_vendor_slices(self) -> None:
        """Reset only vendor and reporting outputs while preserving tender analysis state."""
        self.vendor_documents = {}
        self.compliance_results = {}
        self.matrix_rows = []

        vendor_prefixes = ("VendorDocumentAgent:", "ComplianceAssessmentAgent:", "ReportingAgent")
        self.evidence_references = {
            k: v for k, v in self.evidence_references.items() if not k.startswith(vendor_prefixes)
        }
        self.agent_results = {
            k: v for k, v in self.agent_results.items() if not k.startswith(vendor_prefixes)
        }
        self.execution_status = {
            k: v for k, v in self.execution_status.items() if not k.startswith(vendor_prefixes)
        }
        self.timestamps = {
            k: v for k, v in self.timestamps.items() if not k.startswith(vendor_prefixes)
        }
        self.errors = [
            err for err in self.errors
            if not str(err.get("agent", "")).startswith(vendor_prefixes)
        ]
