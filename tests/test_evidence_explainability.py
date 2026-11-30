import tempfile
import unittest
from unittest.mock import patch

from agents.compliance_assessment_agent import ComplianceAssessmentAgent
from agents.internal.vendor_processing import process_vendor
from agents.reporting_agent import ReportingAgent


class TestEvidenceExplainability(unittest.TestCase):
    def test_deterministic_llm_assisted_human_review_and_missing_explanations_preserved(self):
        # Page 1: Deterministic PAN match
        # Page 2: Anchor-only page requiring LLM Pass 2 (LLM-assisted)
        # Page 3: Corrupted OCR scan (Human review required)
        # Missing: Integrity Pact (no fabricated evidence)
        pages = [
            {"page": 1, "text": "Income Tax Department Permanent Account Number ABCDE1234F"},
            {
                "page": 2,
                "text": "Mandatory document enclosed along with the bid: We hereby confirm full compliance with tender terms.",
            },
            {"page": 3, "text": "p0w3r 0f aTt0rn3y ### @@@ ~~~ corrupted scan"},
        ]

        def _fake_check(req, text):
            return {
                "status": "verified",
                "confidence_percentage": 92,
                "evidence_snippet": "confirm full compliance",
                "reasoning": "Declared full compliance with tender terms.",
            }

        with tempfile.TemporaryDirectory() as tmp_dir, patch(
            "agents.internal.vendor_processing.os.listdir",
            return_value=["bundle.pdf"],
        ), patch(
            "agents.internal.vendor_processing.extract_pdf_pages",
            return_value=pages,
        ), patch(
            "agents.internal.vendor_processing.check_document",
            side_effect=_fake_check,
        ), patch(
            "agents.internal.vendor_processing._assess_document_support",
            side_effect=lambda txt, req: (
                ("strong", "PAN format identifier and PAN context found.")
                if req == "PAN Card" and "ABCDE1234F" in txt
                else (
                    ("supported", "Matched category indicator for Work Order.")
                    if req == "Work Order" and "confirm full compliance" in txt
                    else ("none", "No evidence")
                )
            ),
        ):
            raw = process_vendor(tmp_dir, ["PAN Card", "Work Order", "Power of Attorney", "Integrity Pact"])

        self.assertEqual(raw["PAN Card"]["decision_method"], "Deterministic")
        self.assertEqual(raw["PAN Card"]["page"], 1)
        self.assertIn("PAN", raw["PAN Card"]["reason"])

        self.assertEqual(raw["Work Order"]["decision_method"], "LLM-assisted")
        self.assertEqual(raw["Work Order"]["confidence_percentage"], 92)
        self.assertEqual(raw["Work Order"]["reason"], "Declared full compliance with tender terms.")

        self.assertEqual(raw["Power of Attorney"]["status"], "unreadable")
        self.assertEqual(raw["Power of Attorney"]["decision_method"], "Human review required")
        self.assertTrue(raw["Power of Attorney"]["manual_review_required"])

        self.assertEqual(raw["Integrity Pact"]["status"], "Missing")
        self.assertEqual(raw["Integrity Pact"]["decision_method"], "Deterministic")
        self.assertEqual(raw["Integrity Pact"]["evidence"], "")
        self.assertEqual(raw["Integrity Pact"]["page"], "")
        self.assertIsNone(raw["Integrity Pact"]["confidence_percentage"])

        ca = ComplianceAssessmentAgent().run(
            {
                "vendor_name": "Acme",
                "required_doc_keys": ["PAN Card", "Work Order", "Power of Attorney", "Integrity Pact"],
                "raw_vendor_results": raw,
            }
        )
        rep = ReportingAgent().run(
            {
                "tender_name": "T-1",
                "required_doc_keys": ["PAN Card", "Work Order", "Power of Attorney", "Integrity Pact"],
                "assessed_vendors": [ca.output],
            }
        )
        compiled = rep.output["compiled_results"]["Acme"]
        self.assertEqual(compiled["PAN Card"]["decision_method"], "Deterministic")
        self.assertEqual(compiled["Work Order"]["decision_method"], "LLM-assisted")
        self.assertEqual(compiled["Power of Attorney"]["decision_method"], "Human review required")
        self.assertEqual(compiled["Integrity Pact"]["evidence"], "")


if __name__ == "__main__":
    unittest.main()
