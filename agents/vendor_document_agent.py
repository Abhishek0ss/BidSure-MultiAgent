from typing import Any

from agents.base import BaseAgent
from agents.internal.vendor_processing import process_vendor


class VendorDocumentAgent(BaseAgent):
    """Wraps vendor_processor.process_vendor() for one vendor folder using list[str] keys."""

    name = "VendorDocumentAgent"
    responsibility = "Process one vendor folder against required_doc_keys via process_vendor()."

    def _execute(self, inputs: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
        vendor_name = str(inputs.get("vendor_name") or "").strip()
        vendor_folder = inputs.get("vendor_folder")
        required_documents = inputs.get("required_documents", [])

        if not vendor_name:
            raise ValueError("VendorDocumentAgent requires vendor_name.")
        if not vendor_folder:
            raise ValueError("VendorDocumentAgent requires vendor_folder.")

        if "required_doc_keys" in inputs and inputs["required_doc_keys"] is not None:
            raw_keys = inputs["required_doc_keys"]
            if not isinstance(raw_keys, list) or not all(isinstance(k, str) for k in raw_keys):
                raise TypeError("VendorDocumentAgent requires required_doc_keys to be list[str].")
            required_doc_keys = list(raw_keys)
        else:
            required_doc_keys = [doc["key"] for doc in required_documents]

        tender_deadline = inputs.get("tender_deadline")
        raw_vendor_results = process_vendor(vendor_folder, required_doc_keys, tender_deadline=tender_deadline)
        if not isinstance(raw_vendor_results, dict):
            raw_vendor_results = {}

        evidence_references = [
            {
                "vendor_name": vendor_name,
                "requirement": req_key,
                "status": info.get("status", ""),
                "file": info.get("file", ""),
                "page": info.get("page", ""),
                "evidence": info.get("evidence", ""),
            }
            for req_key, info in raw_vendor_results.items()
            if isinstance(info, dict) and (info.get("page") or info.get("evidence"))
        ]

        output = {
            "vendor_name": vendor_name,
            "raw_vendor_results": raw_vendor_results,
            "required_doc_keys": required_doc_keys,
        }
        return output, evidence_references, "completed"
