import json
import os
import tempfile
import unittest
from unittest.mock import patch

from agents.internal import alias_learner
from agents.internal import requirement_extraction as rext
from agents.internal.document_aliases import normalize_document_name
from agents.requirement_validation_agent import RequirementValidationAgent


class TestRequirementExtraction(unittest.TestCase):
    def test_pass1_deterministic_confidence_and_pass2_bonus_only_on_true(self):
        pages = [
            {
                "page": 1,
                "text": (
                    "Documents to be submitted:\n"
                    "The bidder shall submit PAN Card along with the bid.\n"
                    "The bidder shall submit Integrity Pact.\n"
                    "The bidder shall submit Blacklisting Declaration."
                ),
            }
        ]
        with patch(
            "agents.internal.llm_verification.verify_medium_confidence_batch",
            return_value={"Integrity Pact": True, "Blacklisting Declaration": None},
        ):
            res = rext.extract_requirements(pages)

        by_key = {d["key"]: d for d in res["required_documents"]}
        self.assertEqual(by_key["PAN Card"]["status"], "Verified")
        self.assertNotIn("llm_verified", by_key["PAN Card"])
        self.assertGreaterEqual(by_key["PAN Card"]["confidence_score"], 65)

        self.assertEqual(by_key["Integrity Pact"]["status"], "Verified")
        self.assertTrue(by_key["Integrity Pact"]["llm_verified"])
        self.assertEqual(by_key["Integrity Pact"]["confidence_score"], 63)

        self.assertEqual(by_key["Blacklisting Declaration"]["status"], "Requires Manual Review")
        self.assertIsNone(by_key["Blacklisting Declaration"]["llm_verified"])

    def test_routing_boundaries_39_40_64_65_and_no_bonus_on_false_none_error(self):
        pages = [
            {
                "page": 1,
                "text": (
                    "Documents to be submitted:\n"
                    "The bidder shall submit PAN Card.\n"
                    "The bidder shall submit Integrity Pact.\n"
                    "The bidder shall submit Blacklisting Declaration.\n"
                    "The bidder shall submit Power of Attorney."
                ),
            }
        ]
        # Map candidates deterministically to exact boundary scores 39, 40, 64, 65
        boundary_scores = iter([39, 40, 64, 65])

        def _fake_score(has_llm, alias_type, evidence, total_occurrences):
            self.assertFalse(has_llm)
            return next(boundary_scores)

        with patch.object(rext, "calculate_confidence_score", side_effect=_fake_score), patch(
            "agents.internal.llm_verification.verify_medium_confidence_batch",
            return_value={"Integrity Pact": False, "Blacklisting Declaration": None},
        ) as mock_pass2:
            res = rext.extract_requirements(pages)

        self.assertEqual(mock_pass2.call_count, 1)
        sent_batch = mock_pass2.call_args[0][0]
        # 39 is dropped, 40 and 64 go to Pass 2, 65 auto-accepts without Pass 2
        self.assertNotIn("PAN Card", sent_batch)
        self.assertIn("Integrity Pact", sent_batch)
        self.assertIn("Blacklisting Declaration", sent_batch)
        self.assertNotIn("Power of Attorney", sent_batch)

        by_key = {d["key"]: d for d in res["required_documents"]}
        self.assertNotIn("PAN Card", by_key)
        self.assertEqual(by_key["Integrity Pact"]["status"], "Requires Manual Review")
        self.assertEqual(by_key["Integrity Pact"]["confidence_score"], 40)
        self.assertFalse(by_key["Integrity Pact"]["llm_verified"])

        self.assertEqual(by_key["Blacklisting Declaration"]["status"], "Requires Manual Review")
        self.assertEqual(by_key["Blacklisting Declaration"]["confidence_score"], 64)
        self.assertIsNone(by_key["Blacklisting Declaration"]["llm_verified"])

        self.assertEqual(by_key["Power of Attorney"]["status"], "Verified")
        self.assertEqual(by_key["Power of Attorney"]["confidence_score"], 65)
        self.assertNotIn("llm_verified", by_key["Power of Attorney"])

        # Exception / malformed Pass-2 response must never award +10 bonus
        with patch.object(rext, "calculate_confidence_score", return_value=50), patch(
            "agents.internal.llm_verification.ask_gemma",
            side_effect=[TimeoutError("timeout"), "not-json"],
        ):
            for _ in range(2):
                res_err = rext.extract_requirements(
                    [{"page": 1, "text": "Documents to be submitted: The bidder shall submit Integrity Pact."}]
                )
                doc_err = res_err["required_documents"][0]
                self.assertEqual(doc_err["status"], "Requires Manual Review")
                self.assertEqual(doc_err["confidence_score"], 50)
                self.assertIsNone(doc_err["llm_verified"])

    def test_rejected_filtering_and_power_of_attorney_recognition(self):
        self.assertEqual(normalize_document_name("Power of Attorney"), "Power of Attorney")
        self.assertEqual(normalize_document_name("POA"), "Power of Attorney")

        agent = RequirementValidationAgent()
        res = agent.run(
            {
                "tender_name": "t1.pdf",
                "requirements_json": {
                    "required_documents": [
                        {"key": "PAN Card", "status": "Verified", "confidence_score": 80, "pages": [1]},
                        {"key": "Brochure", "status": "Rejected", "confidence_score": 55, "pages": [2]},
                        {"key": "Integrity Pact", "status": "Requires Manual Review", "confidence_score": 53, "pages": [3]},
                    ]
                },
            }
        )
        self.assertEqual(res.status, "requires_review")
        self.assertEqual(res.output["required_doc_keys"], ["PAN Card"])
        self.assertEqual(len(res.output["rejected_documents"]), 1)
        self.assertEqual(len(res.output["manual_review_documents"]), 1)

        # After human confirmation, Integrity Pact is added to required_doc_keys
        res_confirmed = agent.run(
            {
                "tender_name": "t1.pdf",
                "confirmed_manual_keys": ["Integrity Pact"],
                "requirements_json": {
                    "required_documents": [
                        {"key": "PAN Card", "status": "Verified", "confidence_score": 80, "pages": [1]},
                        {"key": "Brochure", "status": "Rejected", "confidence_score": 55, "pages": [2]},
                        {"key": "Integrity Pact", "status": "Requires Manual Review", "confidence_score": 53, "pages": [3]},
                    ]
                },
            }
        )
        self.assertEqual(res_confirmed.output["required_doc_keys"], ["PAN Card", "Integrity Pact"])

    def test_genuine_financial_false_routes_to_manual_review_while_sample_rejects(self):
        pages = [
            {
                "page": 22,
                "text": (
                    "Documents to be submitted:\n"
                    "For Proof of Annual Turnover any of the following must be furnished: "
                    "Turnover Certificate or Audited Balance Sheet and Profit & Loss account.\n"
                    "For information only, attach sample Brochure."
                ),
            }
        ]
        with patch.object(rext, "calculate_confidence_score", return_value=60), patch(
            "agents.internal.llm_verification.verify_medium_confidence_batch",
            return_value={
                "Turnover Certificate": False,
                "Audited Balance Sheet": False,
                "Profit and Loss Statement": False,
                "Brochure": False,
            },
        ):
            res = rext.extract_requirements(pages)

        by_key = {d["key"]: d for d in res["required_documents"]}
        for fin_key in ("Turnover Certificate", "Audited Balance Sheet", "Profit and Loss Statement"):
            self.assertEqual(by_key[fin_key]["status"], "Requires Manual Review")
            self.assertFalse(by_key[fin_key]["llm_verified"])
            self.assertEqual(by_key[fin_key]["confidence_score"], 60)
        self.assertEqual(by_key["Brochure"]["status"], "Rejected")

    def test_alias_store_integrity_and_temp_learn(self):
        store = alias_learner.load_alias_store()
        self.assertEqual(len(store), 12)
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_file = os.path.join(tmp_dir, "alias_store.json")
            with open(tmp_file, "w", encoding="utf-8") as f:
                json.dump(store, f)
            with patch.object(alias_learner, "ALIAS_FILE", tmp_file):
                alias_learner.learn_alias("Sample Custom Alias", "PAN Card", requires_manual_review=True)
                self.assertIsNone(alias_learner.find_learned_match("Sample Custom Alias"))


if __name__ == "__main__":
    unittest.main()
