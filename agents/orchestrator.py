import logging
import time
from typing import Any

from agents.compliance_assessment_agent import ComplianceAssessmentAgent
from agents.contracts import AgentResult, WorkflowState
from agents.internal.monitoring import log_event, sanitize_text
from agents.reporting_agent import ReportingAgent
from agents.requirement_validation_agent import RequirementValidationAgent
from agents.tender_analysis_agent import TenderAnalysisAgent
from agents.vendor_document_agent import VendorDocumentAgent


class ComplianceOrchestrator:
    """Stateless coordinator managing the five sequential BidSure agents over a shared WorkflowState."""

    def __init__(self) -> None:
        self._tender_agent = TenderAnalysisAgent()
        self._validation_agent = RequirementValidationAgent()
        self._vendor_agent = VendorDocumentAgent()
        self._assessment_agent = ComplianceAssessmentAgent()
        self._reporting_agent = ReportingAgent()

    @staticmethod
    def _record_result(state: WorkflowState, state_key: str, result: AgentResult) -> None:
        """Store an AgentResult into WorkflowState tracking dictionaries."""
        state.agent_results[state_key] = result.to_dict()
        state.execution_status[state_key] = result.status
        state.timestamps[state_key] = result.metadata.get("finished_at", "")
        if result.evidence_references:
            state.evidence_references[state_key] = result.evidence_references
        for err in result.errors:
            state.errors.append({"agent": state_key, "error": err})

    @staticmethod
    def _require_valid_vendor_state(tender_name: str, state: WorkflowState | None) -> WorkflowState:
        """Validate that an existing WorkflowState matches the active tender."""
        if state is None:
            raise ValueError(
                "Missing WorkflowState: upload and extract the tender PDF before running vendor audit."
            )
        if not tender_name or state.tender_id != tender_name:
            raise ValueError(
                f"Mismatched WorkflowState tender_id {state.tender_id!r} for requested tender {tender_name!r}."
            )
        return state

    def run_tender_pipeline(
        self,
        tender_name: str,
        tender_path: str | None = None,
        pages: list[dict[str, Any]] | None = None,
        state: WorkflowState | None = None,
    ) -> WorkflowState:
        """Execute Agents 1 and 2 into a shared WorkflowState for the uploaded tender."""
        if not tender_name:
            raise ValueError("ComplianceOrchestrator.run_tender_pipeline requires tender_name.")

        if state is None:
            state = WorkflowState(tender_id=tender_name)
        elif state.tender_id != tender_name:
            raise ValueError(
                f"Mismatched WorkflowState tender_id {state.tender_id!r} for requested tender {tender_name!r}."
            )

        t0 = time.perf_counter()
        t_result = self._tender_agent.run(
            {
                "tender_name": tender_name,
                "tender_path": tender_path,
                "pages": pages,
            }
        )
        self._record_result(state, "TenderAnalysisAgent", t_result)
        if t_result.status == "failed":
            msg = "; ".join(t_result.errors) or "TenderAnalysisAgent failed."
            log_event(
                "workflow_failed",
                level=logging.ERROR,
                agent="TenderAnalysisAgent",
                operation="run_tender_pipeline",
                status="failed",
                duration_ms=(time.perf_counter() - t0) * 1000,
                error_type="AgentFailure",
                workflow_id=tender_name,
                error_summary=sanitize_text(msg),
            )
            raise ValueError(msg)

        v_result = self._validation_agent.run(
            {
                "tender_name": tender_name,
                "requirements_json": t_result.output["requirements_json"],
            }
        )
        self._record_result(state, "RequirementValidationAgent", v_result)
        if v_result.status == "failed":
            msg = "; ".join(v_result.errors) or "RequirementValidationAgent failed."
            log_event(
                "workflow_failed",
                level=logging.ERROR,
                agent="RequirementValidationAgent",
                operation="run_tender_pipeline",
                status="failed",
                duration_ms=(time.perf_counter() - t0) * 1000,
                error_type="AgentFailure",
                workflow_id=tender_name,
                error_summary=sanitize_text(msg),
            )
            raise ValueError(msg)

        state.tender_requirements = dict(v_result.output)
        if t_result.output.get("tender_deadline") is not None:
            state.tender_requirements["tender_deadline"] = t_result.output.get("tender_deadline")
        wf_status = "requires_review" if v_result.status == "requires_review" else "completed"
        log_event(
            "workflow_requires_review" if wf_status == "requires_review" else "workflow_completed",
            operation="run_tender_pipeline",
            status=wf_status,
            duration_ms=(time.perf_counter() - t0) * 1000,
            workflow_id=tender_name,
        )
        return state

    def prepare_vendor_audit(
        self,
        tender_name: str,
        state: WorkflowState | None,
    ) -> WorkflowState:
        """Validate shared WorkflowState and clear prior vendor/report slices before vendor execution."""
        valid_state = self._require_valid_vendor_state(tender_name=tender_name, state=state)
        valid_state.clear_vendor_slices()
        return valid_state

    def run_vendor_step(
        self,
        vendor_name: str,
        vendor_folder: str,
        state: WorkflowState,
    ) -> dict[str, Any]:
        """Run Agents 3 -> 4 -> incremental Agent 5 for one vendor and return its evaluation payload."""
        if state is None:
            raise ValueError(
                "Missing WorkflowState: upload and extract the tender PDF before running vendor audit."
            )

        required_documents = state.tender_requirements.get("required_documents", [])
        required_doc_keys = list(state.tender_requirements.get("required_doc_keys", []))

        vd_key = f"VendorDocumentAgent:{vendor_name}"
        vd_result = self._vendor_agent.run(
            {
                "vendor_name": vendor_name,
                "vendor_folder": vendor_folder,
                "required_documents": required_documents,
                "required_doc_keys": required_doc_keys,
                "tender_deadline": state.tender_requirements.get("tender_deadline"),
            }
        )
        self._record_result(state, vd_key, vd_result)
        if vd_result.status == "failed":
            raise ValueError("; ".join(vd_result.errors) or f"{vd_key} failed.")

        raw_vendor_results = vd_result.output["raw_vendor_results"]
        state.vendor_documents[vendor_name] = raw_vendor_results

        ca_key = f"ComplianceAssessmentAgent:{vendor_name}"
        ca_result = self._assessment_agent.run(
            {
                "vendor_name": vendor_name,
                "required_doc_keys": required_doc_keys,
                "raw_vendor_results": raw_vendor_results,
            }
        )
        self._record_result(state, ca_key, ca_result)
        if ca_result.status == "failed":
            raise ValueError("; ".join(ca_result.errors) or f"{ca_key} failed.")

        state.compliance_results[vendor_name] = ca_result.output["normalized_results"]

        assessed_vendors = [
            res["output"]
            for key, res in state.agent_results.items()
            if key.startswith("ComplianceAssessmentAgent:") and res.get("status") != "failed"
        ]
        rep_result = self._reporting_agent.run(
            {
                "tender_name": state.tender_id,
                "required_doc_keys": required_doc_keys,
                "assessed_vendors": assessed_vendors,
            }
        )
        self._record_result(state, "ReportingAgent", rep_result)
        if rep_result.status == "failed":
            raise ValueError("; ".join(rep_result.errors) or "ReportingAgent failed.")

        state.matrix_rows = list(rep_result.output["matrix_table_rows"])

        for payload in rep_result.output["evaluation_payloads"]:
            if payload.get("vendor_name") == vendor_name:
                return payload

        raise RuntimeError(f"ReportingAgent did not produce evaluation payload for {vendor_name!r}.")

    def run_vendor_audit(
        self,
        vendors: list[dict[str, Any]],
        tender_name: str,
        state: WorkflowState | None,
    ) -> WorkflowState:
        """Compose prepare_vendor_audit() and run_vendor_step() sequentially across vendors."""
        t0 = time.perf_counter()
        try:
            valid_state = self.prepare_vendor_audit(tender_name=tender_name, state=state)
            for vendor in vendors:
                v_name = vendor.get("name") or vendor.get("vendor_name")
                v_folder = vendor.get("folder") or vendor.get("vendor_folder")
                self.run_vendor_step(vendor_name=v_name, vendor_folder=v_folder, state=valid_state)
        except Exception as exc:
            log_event(
                "workflow_failed",
                level=logging.ERROR,
                operation="run_vendor_audit",
                status="failed",
                duration_ms=(time.perf_counter() - t0) * 1000,
                error_type=type(exc).__name__,
                workflow_id=tender_name,
                error_summary=sanitize_text(exc),
            )
            raise

        any_review = any(
            status == "requires_review"
            for key, status in valid_state.execution_status.items()
            if key.startswith("ComplianceAssessmentAgent:")
        )
        wf_status = "requires_review" if any_review else "completed"
        log_event(
            "workflow_requires_review" if any_review else "workflow_completed",
            operation="run_vendor_audit",
            status=wf_status,
            duration_ms=(time.perf_counter() - t0) * 1000,
            workflow_id=tender_name,
            vendor_count=len(vendors),
        )
        return valid_state
