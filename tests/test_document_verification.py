import tempfile
import unittest
from unittest.mock import patch

from agents.internal import evidence_verification as ev
from agents.internal.document_matching import match_page_for_document
from agents.internal.vendor_processing import process_vendor


class TestDocumentVerification(unittest.TestCase):
    def test_bid_security_vs_bid_security_declaration_separation(self):
        bsd_text = "Bid Security Declaration: We hereby undertake in lieu of EMD to accept suspension."
        emd_match = match_page_for_document(bsd_text, "Bid Security")
        bsd_match = match_page_for_document(bsd_text, "Bid Security Declaration")
        self.assertLess(emd_match["confidence_score"], 0.50)
        self.assertGreaterEqual(bsd_match["confidence_score"], 0.90)

        support_for_emd, _ = ev._assess_document_support(bsd_text, "Bid Security")
        self.assertEqual(support_for_emd, "conflict_or_negative")

    def test_bank_guarantee_safeguards(self):
        issued_bg = (
            "Bank Guarantee No: BG/2026/00123 Issuing Bank: State Bank of India "
            "Beneficiary: IOCL Corporation Guarantee Amount: Rs. 5,00,000 Valid upto: 31/12/2027"
        )
        proforma_bg = "Proforma Format of Bank Guarantee BG No: ________ Issuing Bank: [Name of Bank]"
        missing_notice = "Missing Documents Notice: Bank Guarantee has not been submitted."

        self.assertGreaterEqual(match_page_for_document(issued_bg, "Bank Guarantee")["confidence_score"], 0.90)
        self.assertLess(match_page_for_document(proforma_bg, "Bank Guarantee")["confidence_score"], 0.50)
        self.assertLess(match_page_for_document(missing_notice, "Bank Guarantee")["confidence_score"], 0.50)

    def test_unreadable_and_garbled_ocr_detection(self):
        is_ok, _ = ev._assess_page_readability("### @@@ ~~~ ^^^ ||| ***")
        self.assertFalse(is_ok)
        res = ev.verify_page_content("### @@@ ~~~ ^^^ ||| ***", "PAN Card")
        self.assertEqual(res["status"], "unreadable")

    def test_evidence_grounding_rejects_fabricated_numbers_and_ids(self):
        page = "Permanent Account Number ABCDE1234F Income Tax Department Amount Rs. 5,00,000"
        self.assertTrue(ev._is_evidence_grounded("ABCDE1234F Rs. 5,00,000", page))
        self.assertFalse(ev._is_evidence_grounded("ZZZZZ9999Z", page))
        self.assertFalse(ev._is_evidence_grounded("Rs. 9,99,999", page))

    def test_vendor_llm_exception_routes_candidate_to_unreadable_not_missing(self):
        candidate_text = "Goods and Services Tax Registration Certificate 27ABCDE1234F1Z5 Legal Name Acme"
        with patch.object(ev.ollama, "chat", side_effect=TimeoutError("ollama timeout")):
            r_candidate = ev.verify_page_content(candidate_text, "GST Registration Certificate")
            r_unrelated = ev.verify_page_content(
                "General company brochure describing office locations and history.",
                "PAN Card",
            )
        self.assertEqual(r_candidate["status"], "unreadable")
        self.assertEqual(r_unrelated["status"], "not_found")

    def test_process_vendor_present_missing_unreadable(self):
        with tempfile.TemporaryDirectory() as tmp_dir, patch(
            "agents.internal.vendor_processing.os.listdir",
            return_value=["bundle.pdf"],
        ), patch(
            "agents.internal.vendor_processing.extract_pdf_pages",
            return_value=[
                {"page": 1, "text": "Income Tax Department Permanent Account Number ABCDE1234F"},
                {"page": 2, "text": "p0w3r 0f aTt0rn3y ### @@@ ~~~ corrupted scan"},
            ],
        ):
            res = process_vendor(tmp_dir, ["PAN Card", "Power of Attorney", "Integrity Pact"])

        self.assertEqual(res["PAN Card"]["status"], "Present")
        self.assertEqual(res["PAN Card"]["page"], 1)
        self.assertEqual(res["Power of Attorney"]["status"], "unreadable")
        self.assertEqual(res["Power of Attorney"]["page"], 2)
        self.assertEqual(res["Integrity Pact"]["status"], "Missing")

    def test_gst_vs_non_gst_registration_certificate(self):
        non_gst_text = (
            "Company Statutory Registration Certificate (SYNTHETIC) "
            "Mandatory document enclosed along with the bid for compliance. "
            "Entity: SafeTest Vendor Pvt Ltd | Registration No: EPFO-000111"
        )
        valid_gst_text = (
            "Form GST REG-06 - Goods and Services Tax Registration Certificate (SYNTHETIC) "
            "GSTIN: 00SYNTH9999Z1Z5 Legal Name: SafeTest Vendor Pvt Ltd"
        )
        self.assertLess(match_page_for_document(non_gst_text, "GST Registration Certificate")["confidence_score"], 0.90)
        self.assertGreaterEqual(match_page_for_document(valid_gst_text, "GST Registration Certificate")["confidence_score"], 0.90)

        with tempfile.TemporaryDirectory() as tmp_dir, patch(
            "agents.internal.vendor_processing.os.listdir",
            return_value=["epfo.pdf"],
        ), patch(
            "agents.internal.vendor_processing.extract_pdf_pages",
            return_value=[{"page": 1, "text": non_gst_text}],
        ), patch(
            "agents.internal.vendor_processing.check_document",
            return_value={"status": "not_found", "confidence_percentage": 10, "evidence_snippet": "", "reasoning": "EPFO doc, not GST"},
        ) as mock_llm:
            res = process_vendor(tmp_dir, ["GST Registration Certificate"])
        self.assertEqual(mock_llm.call_count, 1)
        self.assertNotEqual(res["GST Registration Certificate"]["status"], "Present")

    def test_bg_expiry_validation_and_missing_or_ambiguous_deadlines(self):
        valid_bg = (
            "Bank Guarantee No: BG/2026/00123 Issuing Bank: State Bank of India "
            "Beneficiary: DGH Guarantee Amount: Rs. 5,00,000 Valid upto: 31/12/2028"
        )
        expired_bg = (
            "Bank Guarantee No: BG/2020/00999 Issuing Bank: HDFC Bank "
            "Beneficiary: DGH Guarantee Amount: Rs. 5,00,000 Valid upto: 31/12/2021"
        )
        invalid_date_bg = (
            "Bank Guarantee No: BG/2026/00124 Issuing Bank: Axis Bank "
            "Beneficiary: DGH Guarantee Amount: Rs. 5,00,000 Valid upto: 31/02/2026"
        )
        missing_date_bg = (
            "Bank Guarantee No: BG/2026/00125 Issuing Bank: ICICI Bank "
            "Beneficiary: DGH Guarantee Amount: Rs. 5,00,000"
        )

        lvl, _ = ev._assess_document_support(valid_bg, "Bank Guarantee", reference_date="2026-06-30")
        self.assertEqual(lvl, "strong")

        lvl_exp, _ = ev._assess_document_support(expired_bg, "Bank Guarantee", reference_date="2026-06-30")
        self.assertEqual(lvl_exp, "conflict_or_negative")

        lvl_no_ref, _ = ev._assess_document_support(valid_bg, "Bank Guarantee", reference_date=None)
        self.assertEqual(lvl_no_ref, "ambiguous")

        lvl_inv, _ = ev._assess_document_support(invalid_date_bg, "Bank Guarantee", reference_date="2026-06-30")
        self.assertEqual(lvl_inv, "ambiguous")

        lvl_miss, _ = ev._assess_document_support(missing_date_bg, "Bank Guarantee", reference_date="2026-06-30")
        self.assertEqual(lvl_miss, "ambiguous")

    def test_cross_document_entity_and_financial_consistency(self):
        # 1. Matching normalized legal names + equivalent turnover (Lakhs vs Crores) + non-comparable Total Assets
        page_map_clean = [
            {"file": "pan.pdf", "page": 1, "text": "Permanent Account Number: SYNTH1234A Name of Holder: M/s Alpha Engineering Private Limited"},
            {"file": "gst.pdf", "page": 1, "text": "GSTIN: 00SYNTH1234A1Z5 Legal Name: Alpha Engineering Pvt. Ltd."},
            {"file": "turn.pdf", "page": 1, "text": "Annual Turnover Certificate Entity: Alpha Engineering Pvt Ltd FY 2025-26 Turnover: Rs. 180.00 Lakhs"},
            {"file": "bs.pdf", "page": 1, "text": "Audited Balance Sheet Entity: Alpha Engineering Pvt Ltd FY 2025-26 Revenue from operations: Rs. 1.80 Crores\nFY 2025-26 Total Assets: Rs. 950.00 Lakhs"},
        ]
        res_clean = {
            "PAN Card": {"status": "Present", "file": "pan.pdf", "page": 1, "reason": "PAN found."},
            "GST Registration Certificate": {"status": "Present", "file": "gst.pdf", "page": 1, "reason": "GSTIN found."},
            "Turnover Certificate": {"status": "Present", "file": "turn.pdf", "page": 1, "reason": "Turnover found."},
        }
        ev.apply_cross_document_checks(page_map_clean, res_clean)
        self.assertEqual(res_clean["PAN Card"]["status"], "Present")
        self.assertEqual(res_clean["Turnover Certificate"]["status"], "Present")

        # 2. Conflicting legal names -> Requires Manual Review with original_status preserved
        page_map_name_conflict = [
            {"file": "pan.pdf", "page": 1, "text": "Permanent Account Number: SYNTH4444D Name: Delta Synthetic Enterprises"},
            {"file": "gst.pdf", "page": 1, "text": "GSTIN: 00SYNTH4444D1Z5 Legal Name: Gamma Synthetic Solutions Ltd"},
        ]
        res_name_conflict = {
            "PAN Card": {"status": "Present", "file": "pan.pdf", "page": 1, "reason": "PAN found."},
            "GST Registration Certificate": {"status": "Present", "file": "gst.pdf", "page": 1, "reason": "GSTIN found."},
        }
        ev.apply_cross_document_checks(page_map_name_conflict, res_name_conflict)
        self.assertEqual(res_name_conflict["PAN Card"]["status"], "Requires Manual Review")
        self.assertEqual(res_name_conflict["PAN Card"]["original_status"], "Present")
        self.assertIn("Delta Synthetic Enterprises", res_name_conflict["PAN Card"]["reason"])
        self.assertIn("Gamma Synthetic Solutions Ltd", res_name_conflict["PAN Card"]["reason"])

        # 3. Material turnover discrepancy (210 Lakhs vs 32 Lakhs for same FY 2025-26)
        page_map_fin_conflict = [
            {"file": "turn.pdf", "page": 1, "text": "Annual Turnover Certificate Entity: Epsilon Corp FY 2025-26 Turnover: Rs. 210.00 Lakhs"},
            {"file": "bs.pdf", "page": 1, "text": "Audited Balance Sheet Entity: Epsilon Corp FY 2025-26 Total Revenue / Turnover: Rs. 32.00 Lakhs"},
        ]
        res_fin_conflict = {
            "Turnover Certificate": {"status": "Present", "file": "turn.pdf", "page": 1, "reason": "Turnover found."},
        }
        ev.apply_cross_document_checks(page_map_fin_conflict, res_fin_conflict)
        self.assertEqual(res_fin_conflict["Turnover Certificate"]["status"], "Requires Manual Review")
        self.assertEqual(res_fin_conflict["Turnover Certificate"]["original_status"], "Present")
        self.assertIn("2025-26", res_fin_conflict["Turnover Certificate"]["reason"])
        self.assertIn("210.00 Lakhs", res_fin_conflict["Turnover Certificate"]["reason"])
        self.assertIn("32.00 Lakhs", res_fin_conflict["Turnover Certificate"]["reason"])

    def test_pass2_bg_expiry_propagation_and_edge_cases(self):
        class _FakeOllamaResponse(dict):
            def model_dump(self):
                return dict(self)

        valid_bg = (
            "Bank Guarantee No: BG/2026/00123 Issuing Bank: State Bank of India "
            "Beneficiary: DGH Guarantee Amount: Rs. 5,00,000 Valid upto: 31/12/2028"
        )
        expired_bg = (
            "Bank Guarantee No: BG/2020/00999 Issuing Bank: HDFC Bank "
            "Beneficiary: DGH Guarantee Amount: Rs. 5,00,000 Valid upto: 31/12/2021"
        )
        invalid_date_bg = (
            "Bank Guarantee No: BG/2026/00124 Issuing Bank: Axis Bank "
            "Beneficiary: DGH Guarantee Amount: Rs. 5,00,000 Valid upto: 31/02/2026"
        )

        # 1. Tender with additional validity period beyond submission deadline -> must NOT treat submission deadline as BG expiry
        tender_pages_extra = [
            {
                "page": 1,
                "text": (
                    "Bid Submission Deadline: 30/06/2026\n"
                    "Bank Guarantee shall remain valid for 45 days beyond bid submission deadline."
                ),
            }
        ]
        self.assertIsNone(ev.extract_tender_deadline(tender_pages_extra))
        self.assertEqual(
            ev.extract_tender_deadline([{"page": 1, "text": "Bid Submission Deadline: 30/06/2026"}]),
            "2026-06-30",
        )

        # 2. Pass-2 verify_page_content propagates reference_date into _assess_document_support()
        fake_verified = _FakeOllamaResponse({
            "message": {
                "content": (
                    '{"status": "verified", "confidence_percentage": 95, '
                    '"evidence_snippet": "Bank Guarantee No: BG/2026/00123 Valid upto: 31/12/2028", '
                    '"reasoning": "Valid issued BG."}'
                )
            }
        })
        with patch.object(ev, "_assess_document_support", wraps=ev._assess_document_support) as spy_support, patch.object(
            ev.ollama, "chat", return_value=fake_verified
        ) as mock_chat:
            res_valid = ev.check_document("Bank Guarantee", valid_bg, reference_date="2026-06-30")
            self.assertEqual(res_valid["status"], "verified")
            self.assertEqual(spy_support.call_args.kwargs.get("reference_date"), "2026-06-30")
            self.assertEqual(mock_chat.call_count, 1)

        # 3. Expired BG in Pass 2 must NOT be automatically accepted
        with patch.object(ev, "_assess_document_support", wraps=ev._assess_document_support) as spy_support, patch.object(
            ev.ollama, "chat", return_value=fake_verified
        ) as mock_chat:
            res_exp = ev.check_document("Bank Guarantee", expired_bg, reference_date="2026-06-30")
            self.assertEqual(res_exp["status"], "not_found")
            self.assertEqual(spy_support.call_args.kwargs.get("reference_date"), "2026-06-30")
            self.assertEqual(mock_chat.call_count, 0)

        # 4. Missing tender reference_date in Pass 2 -> manual review (unreadable), not auto-accept or reject
        with patch.object(ev.ollama, "chat", return_value=fake_verified):
            res_missing_ref = ev.check_document("Bank Guarantee", valid_bg, reference_date=None)
            self.assertEqual(res_missing_ref["status"], "unreadable")

        # 5. Invalid BG date in Pass 2 -> manual review (unreadable), even if LLM returns verified
        with patch.object(ev.ollama, "chat", return_value=fake_verified):
            res_invalid_dt = ev.check_document("Bank Guarantee", invalid_date_bg, reference_date="2026-06-30")
            self.assertEqual(res_invalid_dt["status"], "unreadable")

        # 6. process_vendor Pass-2 end-to-end (match_page_for_document forced to 0.60) propagates tender_deadline
        with tempfile.TemporaryDirectory() as tmp_dir, patch(
            "agents.internal.vendor_processing.os.listdir",
            return_value=["bg.pdf"],
        ), patch(
            "agents.internal.vendor_processing.extract_pdf_pages",
            return_value=[{"page": 1, "text": valid_bg}],
        ), patch(
            "agents.internal.vendor_processing.match_page_for_document",
            return_value={"confidence_score": 0.60, "matched_keywords": ["bank guarantee"], "evidence_snippet": valid_bg[:120]},
        ), patch.object(ev, "_assess_document_support", wraps=ev._assess_document_support) as spy_support, patch.object(
            ev.ollama, "chat", return_value=fake_verified
        ):
            res_pv = process_vendor(tmp_dir, ["Bank Guarantee"], tender_deadline="2026-06-30")
            self.assertEqual(res_pv["Bank Guarantee"]["status"], "Present")
            self.assertEqual(res_pv["Bank Guarantee"]["decision_method"], "LLM-assisted")
            self.assertTrue(any(c.kwargs.get("reference_date") == "2026-06-30" for c in spy_support.call_args_list))

        # 7. Non-BG verification remains unchanged when reference_date is provided
        pan_text = "Income Tax Department Permanent Account Number ABCDE1234F"
        fake_pan_verified = _FakeOllamaResponse({
            "message": {
                "content": (
                    '{"status": "verified", "confidence_percentage": 96, '
                    '"evidence_snippet": "Permanent Account Number ABCDE1234F", '
                    '"reasoning": "PAN present."}'
                )
            }
        })
        with patch.object(ev.ollama, "chat", return_value=fake_pan_verified):
            res_pan = ev.check_document("PAN Card", pan_text, reference_date="2026-06-30")
            self.assertEqual(res_pan["status"], "verified")


if __name__ == "__main__":
    unittest.main()
