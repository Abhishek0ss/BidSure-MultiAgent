import os
import sys
import types
import unittest
from unittest.mock import patch

import pandas as pd  # noqa: F401 (prevent AppTest patch.dict from reloading numpy)
from streamlit.testing.v1 import AppTest


def _install_mock_mongodb():
    mock_db = types.ModuleType("database.mongodb")
    mock_db.save_tender = lambda *a, **kw: "mock_id"
    mock_db.save_vendor = lambda *a, **kw: "mock_id"
    mock_db.save_evaluation_result = lambda *a, **kw: "mock_id"
    mock_db.get_all_results = lambda: []
    mock_db.check_database_connection = lambda: True
    return mock_db


class TestStreamlitSecurity(unittest.TestCase):
    def test_xss_escaping_css_clamping_labels_aggrid_and_preview(self):
        mock_db = _install_mock_mongodb()
        app_path = os.path.abspath("app.py")
        with open(app_path, "r", encoding="utf-8") as f:
            source = f.read()
        self.assertIn("allow_unsafe_jscode=False", source)
        self.assertNotIn("allow_unsafe_jscode=True", source)

        with patch.dict(sys.modules, {"database.mongodb": mock_db}):
            at = AppTest.from_file(app_path, default_timeout=20)
            at.session_state["required_documents"] = [
                {
                    "key": "<script>alert(1)</script>",
                    "category": "<img src=x onerror=alert(2)>",
                    "confidence": "999;color:red",
                    "pages": [1],
                }
            ]
            at.session_state["matrix_table_rows"] = [
                {"Vendor": "Acme <svg onload=alert(3)>", "Compliance Score": "50.0%"}
            ]
            at.session_state["active_doc_keys"] = ["PAN Card", "Bank Guarantee", "GST Certificate", "Integrity Pact"]
            at.session_state["selected_vendor"] = "Acme <svg onload=alert(3)>"
            at.session_state["last_results"] = {
                "Acme <svg onload=alert(3)>": {
                    "PAN Card": {
                        "status": "Present",
                        "file": '"><svg onload=alert(4)>.pdf',
                        "page": 1,
                        "evidence": "ABCDE1234F",
                        "decision_method": "Deterministic",
                        "reason": "PAN format identifier found.",
                        "confidence_percentage": 95,
                    },
                    "Bank Guarantee": {
                        "status": "unreadable",
                        "file": "bg.pdf",
                        "page": 2,
                        "evidence": "corrupted scan",
                        "decision_method": "Human review required",
                        "reason": "Unreadable OCR text; manual review required.",
                        "manual_review_required": True,
                    },
                    "GST Certificate": {
                        "status": "Missing",
                        "file": "",
                        "page": "",
                        "evidence": "",
                        "decision_method": "Deterministic",
                        "reason": "No matching page found.",
                    },
                    "Integrity Pact": {
                        "status": "Requires Manual Review",
                        "file": "ip.pdf",
                        "page": 3,
                        "evidence": "ambiguous",
                        "decision_method": "Human review required",
                        "reason": "Ambiguous text; manual review required.",
                        "manual_review_required": True,
                    },
                }
            }
            at.run()

            self.assertEqual(len(at.exception), 0)
            md_joined = "\n".join(m.value for m in at.markdown)
            self.assertIn("&quot;&gt;&lt;svg onload=alert(4)&gt;.pdf", md_joined)
            self.assertNotIn("<script>alert(1)</script>", md_joined)
            self.assertIn("Deterministic", md_joined)
            self.assertIn("Human review required", md_joined)
            self.assertIn("GST Certificate", md_joined)

            success_msgs = [s.value for s in at.success]
            warning_msgs = [w.value for w in at.warning]
            error_msgs = [e.value for e in at.error]
            self.assertEqual(success_msgs.count("Found"), 1)
            self.assertIn("Unreadable", warning_msgs)
            self.assertIn("Requires Manual Review", warning_msgs)
            self.assertEqual(len(error_msgs), 0)

            open_btn = [b for b in at.button if b.key == "btn_open_Acme <svg onload=alert(3)>_Bank Guarantee"][0]
            open_btn.click().run()
            self.assertEqual(len(at.exception), 0)
            self.assertEqual(at.session_state["preview"]["page"], 2)
            preview_md = "\n".join(m.value for m in at.markdown)
            self.assertIn("Acme &lt;svg onload=alert(3)&gt;", preview_md)
            self.assertNotIn("<svg onload=alert(3)>", preview_md)
            self.assertTrue(any("corrupted scan" in w.value for w in at.warning))

    def test_tender_required_documents_explainability_and_xss_cards(self):
        import io
        import streamlit as st
        from agents.contracts import WorkflowState

        mock_db = _install_mock_mongodb()
        app_path = os.path.abspath("app.py")

        class _FakeUploadedFile(io.BytesIO):
            name = "sample_tender.pdf"

        fake_tender = _FakeUploadedFile(b"%PDF-1.4")
        wf = WorkflowState(
            tender_id="sample_tender.pdf",
            tender_requirements={
                "raw_candidates": [
                    {
                        "key": "<script>alert(1)</script>",
                        "status": "Verified",
                        "confidence_score": 70,
                        "pages": [1],
                    },
                    {
                        "key": "Integrity Pact",
                        "category": "Legal",
                        "status": "Requires Manual Review",
                        "llm_verified": None,
                        "confidence_score": 53,
                        "pages": [2],
                        "review_reason": "Pass-2 LLM verification was indeterminate.",
                    },
                ],
                "manual_review_documents": [
                    {
                        "key": "Integrity Pact",
                        "category": "Legal",
                        "status": "Requires Manual Review",
                        "llm_verified": None,
                        "confidence_score": 53,
                        "pages": [2],
                        "review_reason": "Pass-2 LLM verification was indeterminate.",
                    }
                ],
                "required_doc_keys": ["<script>alert(1)</script>"],
                "rejected_documents": [
                    {
                        "key": "Brochure",
                        "status": "Rejected",
                        "llm_verified": False,
                        "confidence_score": 48,
                        "pages": [4],
                    }
                ],
            },
        )

        orig_uploader = st.file_uploader
        with patch.dict(sys.modules, {"database.mongodb": mock_db}), patch(
            "streamlit.file_uploader",
            side_effect=lambda label, **kw: fake_tender if label == "Tender PDF" else orig_uploader(label, **kw),
        ):
            at = AppTest.from_file(app_path, default_timeout=20)
            at.session_state["processed_tender_name"] = "sample_tender.pdf"
            at.session_state["tender_extraction_done"] = True
            at.session_state["workflow_state"] = wf
            at.session_state["required_documents"] = [
                {
                    "key": "<script>alert(1)</script>",
                    "category": "<img src=x onerror=alert(2)>",
                    "confidence": "999;color:red",
                    "pages": [1],
                },
                {
                    "key": "Integrity Pact",
                    "category": "Legal",
                    "confidence": 53,
                    "pages": [2],
                },
            ]
            at.run()

            self.assertEqual(len(at.exception), 0)
            md_joined = "\n".join(m.value for m in at.markdown)
            self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", md_joined)
            self.assertIn("&lt;img src=x onerror=alert(2)&gt;", md_joined)
            self.assertIn("width:0%;", md_joined)
            self.assertNotIn("<script>alert(1)</script>", md_joined)
            self.assertIn("Requires Manual Review", md_joined)
            self.assertIn("Human review required", md_joined)
            self.assertIn("Tender Candidates Requiring Manual Review", md_joined)
            self.assertIn("Pass-2 LLM verification was indeterminate.", md_joined)
            self.assertIn("Rejected Tender Candidates", md_joined)
            self.assertIn("Brochure", md_joined)

            # Confirm Integrity Pact via UI checkbox + button -> added to required_doc_keys
            cb = [c for c in at.checkbox if c.key == "confirm_mr_req_0_Integrity Pact"][0]
            cb.check()
            btn = [b for b in at.button if b.key == "btn_confirm_manual_reqs"][0]
            btn.click().run()
            self.assertEqual(len(at.exception), 0)
            self.assertIn("Integrity Pact", at.session_state["workflow_state"].tender_requirements["required_doc_keys"])
            self.assertTrue(any(d["key"] == "Integrity Pact" for d in at.session_state["required_documents"]))


if __name__ == "__main__":
    unittest.main()
