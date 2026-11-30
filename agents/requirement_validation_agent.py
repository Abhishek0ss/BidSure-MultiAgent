from typing import Any

from agents.base import BaseAgent


class RequirementValidationAgent(BaseAgent):
    """Separates complete original extraction candidates from simplified app.py required documents."""

    name = "RequirementValidationAgent"
    responsibility = (
        "Preserve raw extraction candidates, filter Rejected entries identically to app.py, "
        "retain rejected/manual-review audit lists, and output required_doc_keys."
    )

    def _execute(self, inputs: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
        tender_name = str(inputs.get("tender_name") or "").strip()
        requirements_json = inputs.get("requirements_json")

        raw_items = (
            requirements_json.get("required_documents", [])
            if isinstance(requirements_json, dict)
            else []
        )
        if not isinstance(raw_items, list):
            raw_items = []

        raw_candidates: list[dict[str, Any]] = [
            dict(doc) for doc in raw_items if isinstance(doc, dict)
        ]

        confirmed_manual_keys = inputs.get("confirmed_manual_keys") or []
        confirmed_set = {
            str(k).strip().lower()
            for k in confirmed_manual_keys
            if str(k).strip()
        }

        # Exclude status == "Rejected" and empty keys; require human confirmation before
        # adding "Requires Manual Review" candidates to required_doc_keys.
        all_docs_dict: dict[str, dict[str, Any]] = {}
        rejected_documents: list[dict[str, Any]] = []
        manual_review_documents: list[dict[str, Any]] = []

        for doc in raw_candidates:
            status_val = doc.get("status")
            if status_val == "Rejected":
                rejected_documents.append(doc)
                continue

            doc_key = doc.get("key")
            if not doc_key:
                continue

            if status_val == "Requires Manual Review":
                manual_review_documents.append(doc)
                if doc_key.lower() not in confirmed_set:
                    continue

            all_docs_dict[doc_key.lower()] = {
                "key": doc_key,
                "category": doc.get("category", "Other"),
                "confidence": doc.get("confidence_score", 100),
                "pages": doc.get("pages", []),
            }

        required_documents = list(all_docs_dict.values())
        required_doc_keys = [doc["key"] for doc in required_documents]

        evidence_references = [
            {
                "tender_name": tender_name,
                "key": doc.get("key", ""),
                "pages": doc.get("pages", []),
                "status": doc.get("status"),
            }
            for doc in manual_review_documents
        ]

        output = {
            "raw_candidates": raw_candidates,
            "required_documents": required_documents,
            "required_doc_keys": required_doc_keys,
            "rejected_documents": rejected_documents,
            "manual_review_documents": manual_review_documents,
        }
        status = "requires_review" if manual_review_documents else "completed"
        return output, evidence_references, status
