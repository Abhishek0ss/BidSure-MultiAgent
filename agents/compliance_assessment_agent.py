from typing import Any

from agents.base import BaseAgent
from agents.internal.document_aliases import normalize_document_name
from agents.internal.monitoring import mask_pii_for_presentation


class ComplianceAssessmentAgent(BaseAgent):
    """Normalizes vendor results and computes exact compliance rows and scores matching app.py."""

    name = "ComplianceAssessmentAgent"
    responsibility = "Normalize vendor result keys and compute matrix row, counts, and score identically to app.py."

    def _execute(self, inputs: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
        vendor_name = str(inputs.get("vendor_name") or "").strip()
        required_doc_keys = list(inputs.get("required_doc_keys") or [])
        raw_vendor_results = inputs.get("raw_vendor_results") or {}

        if not vendor_name:
            raise ValueError("ComplianceAssessmentAgent requires vendor_name.")

        # Normalize all extracted document names (app.py:707-714) and mask PII for presentation/persistence
        normalized_results: dict[str, dict[str, Any]] = {}
        for k, v in raw_vendor_results.items():
            std = normalize_document_name(k)
            target_key = std if std else k
            if isinstance(v, dict):
                masked_entry = dict(v)
                if isinstance(masked_entry.get("evidence"), str):
                    masked_entry["evidence"] = mask_pii_for_presentation(masked_entry["evidence"])
                if isinstance(masked_entry.get("reason"), str):
                    masked_entry["reason"] = mask_pii_for_presentation(masked_entry["reason"])
                normalized_results[target_key] = masked_entry
            else:
                normalized_results[target_key] = v

        vendor_row: dict[str, str] = {"Vendor": vendor_name}
        manual_review_items: list[dict[str, Any]] = []

        # Safe evaluation rendering (app.py:731-740)
        review_statuses = {"unreadable", "requires manual review", "requires_review", "manual_review"}
        for doc_key in required_doc_keys:
            info = normalized_results.get(doc_key)
            raw_status = str((info or {}).get("status") or "").strip().lower()

            if info and raw_status in {"present", "verified"}:
                page_num = info.get("page") or 1
                vendor_row[doc_key] = f"Given (P{page_num})"
            elif info and raw_status in review_statuses:
                vendor_row[doc_key] = "⚠️ Unreadable" if raw_status == "unreadable" else "⚠️ Manual Review"
                manual_review_items.append(
                    {
                        "vendor_name": vendor_name,
                        "requirement": doc_key,
                        "status": info.get("status", "Requires Manual Review"),
                        "file": info.get("file", ""),
                        "page": info.get("page", ""),
                        "evidence": info.get("evidence", ""),
                        "reason": info.get("reason", ""),
                    }
                )
            else:
                vendor_row[doc_key] = "❌ Missing"

        # Scoring parity (app.py:742-749): unreadable/manual-review remains in total denominator and counts 0 in present
        total = len(required_doc_keys)
        present = sum(
            1
            for doc_key in required_doc_keys
            if str((normalized_results.get(doc_key) or {}).get("status") or "").strip().lower() in {"present", "verified"}
        )
        unreadable = sum(
            1
            for doc_key in required_doc_keys
            if str((normalized_results.get(doc_key) or {}).get("status") or "").strip().lower() in review_statuses
        )
        missing = total - present - unreadable
        score = round((present / total) * 100, 2) if total > 0 else 0

        vendor_row["Compliance Score"] = f"{score}%"

        evidence_references = [
            {
                "vendor_name": vendor_name,
                "requirement": doc_key,
                "status": (normalized_results.get(doc_key) or {}).get("status", "Missing"),
                "file": (normalized_results.get(doc_key) or {}).get("file", ""),
                "page": (normalized_results.get(doc_key) or {}).get("page", ""),
                "evidence": (normalized_results.get(doc_key) or {}).get("evidence", ""),
            }
            for doc_key in required_doc_keys
            if (normalized_results.get(doc_key) or {}).get("page")
        ]

        output = {
            "vendor_name": vendor_name,
            "normalized_results": normalized_results,
            "total": total,
            "present": present,
            "unreadable": unreadable,
            "missing": missing,
            "score": score,
            "vendor_row": vendor_row,
            "manual_review_items": manual_review_items,
        }
        status = "requires_review" if manual_review_items else "completed"
        return output, evidence_references, status
