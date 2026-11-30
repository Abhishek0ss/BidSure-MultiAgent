import unittest

from agents.compliance_assessment_agent import ComplianceAssessmentAgent


class TestComplianceAssessment(unittest.TestCase):
    def test_scoring_parity_with_unreadable_in_denominator(self):
        agent = ComplianceAssessmentAgent()
        res = agent.run(
            {
                "vendor_name": "Beta Corp",
                "required_doc_keys": ["PAN Card", "Bank Guarantee", "GST Registration Certificate", "Integrity Pact"],
                "raw_vendor_results": {
                    "PAN Card": {"status": "Present", "file": "pan.pdf", "page": 2, "evidence": "ABCDE1234F"},
                    "Bank Guarantee": {"status": "unreadable", "file": "bg.pdf", "page": 1, "evidence": "blur"},
                    "GST Registration Certificate": {"status": "Missing", "file": "", "page": "", "evidence": ""},
                },
            }
        )
        self.assertEqual(res.status, "requires_review")
        self.assertEqual(res.output["total"], 4)
        self.assertEqual(res.output["present"], 1)
        self.assertEqual(res.output["unreadable"], 1)
        self.assertEqual(res.output["missing"], 2)
        self.assertEqual(res.output["score"], 25.0)
        row = res.output["vendor_row"]
        self.assertEqual(row["PAN Card"], "Given (P2)")
        self.assertEqual(row["Bank Guarantee"], "⚠️ Unreadable")
        self.assertEqual(row["GST Registration Certificate"], "❌ Missing")
        self.assertEqual(row["Integrity Pact"], "❌ Missing")
        self.assertEqual(row["Compliance Score"], "25.0%")


if __name__ == "__main__":
    unittest.main()
