from typing import Any

from agents.base import BaseAgent
from agents.internal.monitoring import mask_pii_for_presentation


def _mask_doc_results(doc_results: dict[str, Any]) -> dict[str, Any]:
    masked: dict[str, Any] = {}
    for k, v in (doc_results or {}).items():
        if isinstance(v, dict):
            item = dict(v)
            if "evidence" in item and isinstance(item["evidence"], str):
                item["evidence"] = mask_pii_for_presentation(item["evidence"])
            if "reason" in item and isinstance(item["reason"], str):
                item["reason"] = mask_pii_for_presentation(item["reason"])
            masked[k] = item
        else:
            masked[k] = v
    return masked


class ReportingAgent(BaseAgent):
    """Formats UI matrix rows, compiled results, and save_evaluation_result payloads without writing to DB."""

    name = "ReportingAgent"
    responsibility = (
        "Build compiled_results/last_results, matrix_table_rows, active_doc_keys, "
        "initial_preview=None, and MongoDB-ready evaluation_payloads without DB writes."
    )

    def _execute(self, inputs: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
        tender_name = str(inputs.get("tender_name") or "").strip()
        required_doc_keys = list(inputs.get("required_doc_keys") or [])
        assessed_vendors = list(inputs.get("assessed_vendors") or [])

        compiled_results: dict[str, dict[str, Any]] = {}
        matrix_table_rows: list[dict[str, Any]] = []
        evaluation_payloads: list[dict[str, Any]] = []

        for assessed in assessed_vendors:
            vendor_name = assessed["vendor_name"]
            normalized_results = _mask_doc_results(assessed["normalized_results"])
            vendor_row = assessed["vendor_row"]
            score = assessed["score"]

            compiled_results[vendor_name] = normalized_results
            matrix_table_rows.append(vendor_row)
            evaluation_payloads.append(
                {
                    "vendor_name": vendor_name,
                    "tender_name": tender_name,
                    "status": "Completed",
                    "score": score,
                    "document_results": normalized_results,
                }
            )

        output = {
            "compiled_results": compiled_results,
            "last_results": compiled_results,
            "matrix_table_rows": matrix_table_rows,
            "active_doc_keys": list(required_doc_keys),
            "initial_preview": None,
            "evaluation_payloads": evaluation_payloads,
        }
        return output, [], "completed"
