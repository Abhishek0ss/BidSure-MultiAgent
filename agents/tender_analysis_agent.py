from typing import Any

from agents.base import BaseAgent
from agents.internal.evidence_verification import extract_tender_deadline
from agents.internal.pdf_processing import extract_pdf_pages
from agents.internal.requirement_extraction import extract_requirements


class TenderAnalysisAgent(BaseAgent):
    """Ingests tender PDF pages and invokes single-pass requirement extraction."""

    name = "TenderAnalysisAgent"
    responsibility = "Extract tender PDF pages (if not supplied) and run extract_requirements() once."

    def _execute(self, inputs: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
        tender_name = str(inputs.get("tender_name") or "").strip()
        tender_path = inputs.get("tender_path")
        pages = inputs.get("pages")

        if pages is None:
            if not tender_path:
                raise ValueError("TenderAnalysisAgent requires tender_path when pages is None.")
            pages = extract_pdf_pages(tender_path)

        requirements_json = extract_requirements(pages)
        if not isinstance(requirements_json, dict):
            requirements_json = {"required_documents": []}

        raw_required_documents = requirements_json.get("required_documents", [])
        if not isinstance(raw_required_documents, list):
            raw_required_documents = []

        evidence_references = [
            {
                "tender_name": tender_name,
                "key": item.get("key", ""),
                "pages": item.get("pages", []),
                "status": item.get("status"),
                "confidence_score": item.get("confidence_score"),
            }
            for item in raw_required_documents
            if isinstance(item, dict)
        ]

        output = {
            "pages": pages,
            "requirements_json": requirements_json,
            "raw_required_documents": raw_required_documents,
            "page_count": len(pages),
            "tender_deadline": extract_tender_deadline(pages),
        }
        return output, evidence_references, "completed"
