import tempfile
import unittest
from unittest.mock import patch

from agents.base import BaseAgent
from agents.contracts import AgentResult, WorkflowState
from agents.orchestrator import ComplianceOrchestrator


class _DummyFailAgent(BaseAgent):
    name = "DummyFailAgent"
    responsibility = "Raise error for contract testing."

    def _execute(self, inputs):
        raise RuntimeError("boom")


class TestAgentContracts(unittest.TestCase):
    def test_agent_result_to_dict_and_base_agent_error_capture(self):
        res = _DummyFailAgent().run({"tender_name": "T-1"})
        self.assertIsInstance(res, AgentResult)
        self.assertEqual(res.status, "failed")
        self.assertEqual(res.output, {})
        self.assertIn("RuntimeError: boom", res.errors[0])
        self.assertIn("duration_ms", res.metadata)
        as_dict = res.to_dict()
        self.assertEqual(as_dict["agent_name"], "DummyFailAgent")
        self.assertEqual(as_dict["status"], "failed")

    def test_workflow_state_clear_vendor_slices_preserves_tender(self):
        state = WorkflowState(
            tender_id="tender.pdf",
            tender_requirements={"required_doc_keys": ["PAN Card"]},
            vendor_documents={"Acme": {"PAN Card": {"status": "Present"}}},
            compliance_results={"Acme": {"PAN Card": {"status": "Present"}}},
            matrix_rows=[{"Vendor": "Acme"}],
            execution_status={
                "TenderAnalysisAgent": "completed",
                "VendorDocumentAgent:Acme": "completed",
                "ReportingAgent": "completed",
            },
        )
        state.clear_vendor_slices()
        self.assertEqual(state.tender_requirements["required_doc_keys"], ["PAN Card"])
        self.assertEqual(state.vendor_documents, {})
        self.assertEqual(state.matrix_rows, [])
        self.assertIn("TenderAnalysisAgent", state.execution_status)
        self.assertNotIn("VendorDocumentAgent:Acme", state.execution_status)
        self.assertNotIn("ReportingAgent", state.execution_status)

    def test_orchestrator_end_to_end_with_mocked_db_ordering(self):
        orchestrator = ComplianceOrchestrator()
        pages = [
            {
                "page": 1,
                "text": "Documents to be submitted: The bidder shall submit PAN Card along with the bid.",
            }
        ]
        state = orchestrator.run_tender_pipeline(tender_name="t1.pdf", pages=pages)
        self.assertIn("PAN Card", state.tender_requirements["required_doc_keys"])
        self.assertEqual(state.execution_status["TenderAnalysisAgent"], "completed")

        with tempfile.TemporaryDirectory() as tmp_dir:
            vendor_dir = f"{tmp_dir}/acme"
            import os

            os.makedirs(vendor_dir, exist_ok=True)
            with patch("agents.internal.vendor_processing.os.listdir", return_value=["pan.pdf"]), patch(
                "agents.internal.vendor_processing.extract_pdf_pages",
                return_value=[{"page": 1, "text": "Income Tax Department Permanent Account Number ABCDE1234F"}],
            ):
                payload = orchestrator.run_vendor_step(
                    vendor_name="Acme",
                    vendor_folder=vendor_dir,
                    state=state,
                )

        self.assertEqual(payload["vendor_name"], "Acme")
        self.assertEqual(payload["tender_name"], "t1.pdf")
        self.assertEqual(payload["score"], 100.0)
        self.assertEqual(payload["document_results"]["PAN Card"]["status"], "Present")

    def test_orchestrator_requires_valid_state_for_vendor_audit(self):
        orchestrator = ComplianceOrchestrator()
        with self.assertRaises(ValueError):
            orchestrator.prepare_vendor_audit(tender_name="t1.pdf", state=None)
        bad_state = WorkflowState(tender_id="other.pdf")
        with self.assertRaises(ValueError):
            orchestrator.prepare_vendor_audit(tender_name="t1.pdf", state=bad_state)


if __name__ == "__main__":
    unittest.main()
