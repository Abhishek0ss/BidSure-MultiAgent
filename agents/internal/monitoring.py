"""Lightweight standard-library structured JSON monitoring for BidSure AI."""

from datetime import datetime, timezone
import json
import logging
import re
from typing import Any

LOGGER_NAME = "bidsure.monitoring"

_MONGO_CRED_RE = re.compile(
    r"(mongodb(?:\+srv)?://)([^\s]+)@([A-Za-z0-9._\-]+(?::\d+)?(?:,[A-Za-z0-9._\-]+(?::\d+)?)*(?=[/?#\s\"']|$))",
    re.IGNORECASE,
)
_SECRET_KV_RE = re.compile(
    r"(?i)\b(password|passwd|secret|token|api_key|apikey|mongo_uri)\s*[:=]\s*[^\s,;\"']+"
)
_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_GSTIN_RE = re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b")
_EMAIL_RE = re.compile(r"\b([A-Za-z0-9._%+-])[A-Za-z0-9._%+-]*@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+91[-\s]?)?[6-9]\d{4}[-\s]?\d{5}(?!\d)")
_BANK_ACCT_RE = re.compile(r"(?<!\d)\d{9,18}(?!\d)")


def mask_pii_for_presentation(value: Any) -> str:
    """Mask PAN, GSTIN, email, phone, and bank account identifiers for UI/DB/export presentation."""
    if value is None:
        return ""
    text = str(value)
    text = _GSTIN_RE.sub(lambda m: f"{m.group(0)[:2]}XXXXX****X{m.group(0)[12:]}", text)
    text = _PAN_RE.sub(lambda m: f"XXXXX{m.group(0)[5:]}", text)
    text = _EMAIL_RE.sub(r"\1***@\2", text)
    text = _PHONE_RE.sub(
        lambda m: "[MASKED_PHONE:" + "".join(ch for ch in m.group(0) if ch.isdigit())[-4:] + "]",
        text,
    )
    text = _BANK_ACCT_RE.sub(
        lambda m: f"{'X' * (len(m.group(0)) - 4)}{m.group(0)[-4:]}",
        text,
    )
    return text
_SENSITIVE_KEYS = {
    "prompt",
    "prompt_content",
    "raw_response",
    "response_text",
    "page_text",
    "pdf_text",
    "password",
    "secret",
    "mongo_uri",
    "api_key",
    "token",
}


def sanitize_text(value: Any, max_len: int = 200) -> str:
    """Redact credentials, PAN/GSTIN identifiers, and truncate long strings for safe logging."""
    if value is None:
        return ""
    text = str(value)
    text = _MONGO_CRED_RE.sub(r"\1[REDACTED_CREDENTIALS]@\3", text)
    text = _SECRET_KV_RE.sub(r"\1=[REDACTED]", text)
    text = _PAN_RE.sub("[REDACTED_PAN]", text)
    text = _GSTIN_RE.sub("[REDACTED_GSTIN]", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > max_len:
        return text[: max_len - 3] + "..."
    return text


def extract_ollama_tokens(response: Any) -> dict[str, Any]:
    """Extract actual Ollama token counts when present; otherwise mark as unavailable."""
    data: dict[str, Any] = {}
    if isinstance(response, dict):
        data = response
    elif hasattr(response, "model_dump"):
        try:
            dumped = response.model_dump()
            if isinstance(dumped, dict):
                data = dumped
        except Exception:
            data = {}
    else:
        for field in ("prompt_eval_count", "eval_count"):
            if hasattr(response, field):
                data[field] = getattr(response, field)

    prompt_tokens = data.get("prompt_eval_count")
    eval_tokens = data.get("eval_count")
    has_prompt = isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool)
    has_eval = isinstance(eval_tokens, int) and not isinstance(eval_tokens, bool)

    if has_prompt or has_eval:
        total = (prompt_tokens if has_prompt else 0) + (eval_tokens if has_eval else 0)
        return {
            "token_usage_status": "available",
            "prompt_eval_count": prompt_tokens if has_prompt else None,
            "eval_count": eval_tokens if has_eval else None,
            "total_tokens": total if (has_prompt and has_eval) else None,
        }

    return {
        "token_usage_status": "unavailable",
        "prompt_eval_count": None,
        "eval_count": None,
        "total_tokens": None,
    }


class JsonLogFormatter(logging.Formatter):
    """Format LogRecord entries into single-line JSON payloads."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "event": getattr(record, "event", record.getMessage()),
            "agent": getattr(record, "agent", None),
            "operation": getattr(record, "operation", None),
            "status": getattr(record, "status", None),
            "duration_ms": getattr(record, "duration_ms", None),
            "error_type": getattr(record, "error_type", None),
            "workflow_id": getattr(record, "workflow_id", None),
        }
        extra_fields = getattr(record, "extra_fields", None)
        if isinstance(extra_fields, dict):
            for key, val in extra_fields.items():
                if str(key).lower() in _SENSITIVE_KEYS:
                    continue
                payload[key] = sanitize_text(val) if isinstance(val, str) else val
        return json.dumps(payload, default=str)


def get_monitor_logger() -> logging.Logger:
    """Return the singleton structured JSON logger for BidSure monitoring."""
    logger = logging.getLogger(LOGGER_NAME)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def log_event(
    event: str,
    *,
    level: int = logging.INFO,
    agent: str | None = None,
    operation: str | None = None,
    status: str | None = None,
    duration_ms: float | None = None,
    error_type: str | None = None,
    workflow_id: str | None = None,
    **extra_fields: Any,
) -> None:
    """Emit a structured JSON monitoring event without ever raising into caller workflows."""
    try:
        logger = get_monitor_logger()
        logger.log(
            level,
            event,
            extra={
                "event": event,
                "agent": agent,
                "operation": operation,
                "status": status,
                "duration_ms": round(float(duration_ms), 3) if duration_ms is not None else None,
                "error_type": error_type,
                "workflow_id": sanitize_text(workflow_id, max_len=120) if workflow_id else None,
                "extra_fields": extra_fields,
            },
        )
    except Exception:
        pass
