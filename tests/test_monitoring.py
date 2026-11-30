import io
import json
import logging
import unittest
from unittest.mock import patch

from agents.base import BaseAgent
from agents.internal import evidence_verification as ev
from agents.internal import monitoring
from agents.internal import ollama_client
from agents.orchestrator import ComplianceOrchestrator


class _OkAgent(BaseAgent):
    name = "OkAgent"
    responsibility = "Test success"

    def _execute(self, inputs):
        return {"ok": True}, [], "completed"


class _FailAgent(BaseAgent):
    name = "FailAgent"
    responsibility = "Test failure"

    def _execute(self, inputs):
        raise ValueError("PAN=ABCDE1234F mongodb+srv://user:secret@cluster.example.com/db")


class TestMonitoring(unittest.TestCase):
    def _capture_records(self):
        stream = io.StringIO()
        logger = monitoring.get_monitor_logger()
        orig_handlers = list(logger.handlers)
        handler = logging.StreamHandler(stream)
        handler.setFormatter(monitoring.JsonLogFormatter())
        logger.handlers = [handler]
        return stream, logger, orig_handlers

    def _parse_lines(self, stream):
        return [json.loads(line) for line in stream.getvalue().strip().splitlines() if line.strip()]

    def test_agent_and_workflow_events_and_privacy_redaction(self):
        stream, logger, orig = self._capture_records()
        try:
            _OkAgent().run({"tender_name": "T-100"})
            _FailAgent().run({"tender_name": "T-100"})

            orch = ComplianceOrchestrator()
            orch.run_tender_pipeline(
                tender_name="T-100",
                pages=[{"page": 1, "text": "Documents to be submitted: The bidder shall submit PAN Card along with the bid."}],
            )
            with self.assertRaises(ValueError):
                orch.prepare_vendor_audit("T-100", None)
        finally:
            logger.handlers = orig

        events = self._parse_lines(stream)
        names = [e["event"] for e in events]
        self.assertIn("agent_started", names)
        self.assertIn("agent_completed", names)
        self.assertIn("agent_failed", names)
        self.assertIn("workflow_completed", names)

        raw_log_text = stream.getvalue()
        self.assertNotIn("ABCDE1234F", raw_log_text)
        self.assertNotIn("user:secret@", raw_log_text)
        self.assertIn("[REDACTED_PAN]", raw_log_text)
        self.assertIn("[REDACTED_CREDENTIALS]@cluster.example.com", raw_log_text)

    def test_sanitize_text_mongodb_special_password_chars(self):
        cases = [
            "mongodb+srv://admin:p@ssw0rd@cluster0.sqw986u.mongodb.net/tender_audit_db?retryWrites=true",
            "mongodb://svc_user:p:a/s@s#1@db1.internal:27017,db2.internal:27017/prod",
            "mongodb://readonly@localhost:27017/local",
        ]
        for uri in cases:
            redacted = monitoring.sanitize_text(uri)
            self.assertNotIn("p@ssw0rd", redacted)
            self.assertNotIn("p:a/s@s#1", redacted)
            self.assertNotIn("admin:", redacted)
            self.assertNotIn("svc_user:", redacted)
            self.assertIn("[REDACTED_CREDENTIALS]@", redacted)
        self.assertIn("cluster0.sqw986u.mongodb.net/tender_audit_db", monitoring.sanitize_text(cases[0]))
        self.assertIn("db1.internal:27017,db2.internal:27017/prod", monitoring.sanitize_text(cases[1]))

    def test_ollama_token_counts_available_vs_unavailable(self):
        stream, logger, orig = self._capture_records()
        try:
            with patch.object(
                ollama_client.client,
                "chat",
                return_value={"message": {"content": "{}"}, "prompt_eval_count": 120, "eval_count": 30},
            ):
                ollama_client.ask_gemma("SECRET_PROMPT_BODY_DO_NOT_LOG")

            with patch.object(
                ollama_client.client,
                "chat",
                return_value={"message": {"content": "{}"}},
            ):
                ollama_client.ask_gemma("ANOTHER_SECRET_PROMPT")

            with patch.object(ev.ollama, "chat", side_effect=TimeoutError("timeout")):
                ev.verify_page_content(
                    "Goods and Services Tax Registration Certificate 27ABCDE1234F1Z5 Acme",
                    "GST Registration Certificate",
                )
        finally:
            logger.handlers = orig

        raw = stream.getvalue()
        self.assertNotIn("SECRET_PROMPT_BODY_DO_NOT_LOG", raw)
        self.assertNotIn("ANOTHER_SECRET_PROMPT", raw)
        self.assertNotIn("27ABCDE1234F1Z5", raw)

        events = self._parse_lines(stream)
        llm_events = [e for e in events if e["event"] == "llm_request"]
        self.assertEqual(llm_events[0]["token_usage_status"], "available")
        self.assertEqual(llm_events[0]["prompt_eval_count"], 120)
        self.assertEqual(llm_events[0]["eval_count"], 30)
        self.assertEqual(llm_events[0]["total_tokens"], 150)

        self.assertEqual(llm_events[1]["token_usage_status"], "unavailable")
        self.assertIsNone(llm_events[1]["prompt_eval_count"])
        self.assertIsNone(llm_events[1]["total_tokens"])

        fail_events = [e for e in events if e["event"] == "llm_verification_failed"]
        self.assertEqual(len(fail_events), 1)
        self.assertEqual(fail_events[0]["error_type"], "TimeoutError")
        self.assertEqual(fail_events[0]["token_usage_status"], "unavailable")

    def test_logging_failure_never_breaks_workflow(self):
        with patch("agents.internal.monitoring.get_monitor_logger", side_effect=RuntimeError("logger broken")):
            res = _OkAgent().run({"tender_name": "T-safe"})
        self.assertEqual(res.status, "completed")
        self.assertEqual(res.output, {"ok": True})

    def test_pii_masking_for_presentation_preserves_grounding_and_masks_outputs(self):
        raw_page = (
            "INCOME TAX DEPARTMENT Permanent Account Number: ABCDE1234F "
            "GSTIN: 27ABCDE1234F1Z5 Bank Account: 999988887777 "
            "Phone: +91-9876543210 Email: vendor@example.com "
            "Amount: Rs. 5,00,000 Valid upto: 31/12/2028"
        )
        # Internal grounding must still work on unmasked page text
        self.assertTrue(ev._is_evidence_grounded("ABCDE1234F Rs. 5,00,000", raw_page))

        masked = monitoring.mask_pii_for_presentation(raw_page)
        self.assertNotIn("ABCDE1234F", masked)
        self.assertNotIn("27ABCDE1234F1Z5", masked)
        self.assertNotIn("999988887777", masked)
        self.assertNotIn("9876543210", masked)
        self.assertNotIn("vendor@example.com", masked)
        self.assertIn("Rs. 5,00,000", masked)
        self.assertIn("31/12/2028", masked)
        self.assertIn("7777", masked)


if __name__ == "__main__":
    unittest.main()
