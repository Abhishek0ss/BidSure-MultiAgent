# document_matcher.py
import re
from agents.internal.document_aliases import normalize_document_name
from agents.internal.document_keywords import DOCUMENT_KEYWORDS 

def match_page_for_document(
    page_text: str,
    requirement_name: str,
    lower_page_text: str = None
):
    """
    Pure keyword & alias based document matcher.
    """

    if lower_page_text is None:
        lower_page_text = page_text.lower()

    # --------------------------------------------------
    # Normalize requirement
    # --------------------------------------------------
    standard_doc = normalize_document_name(requirement_name)

    if standard_doc and standard_doc in DOCUMENT_KEYWORDS:
        aliases = DOCUMENT_KEYWORDS[standard_doc]
    elif requirement_name in DOCUMENT_KEYWORDS:
        standard_doc = requirement_name
        aliases = DOCUMENT_KEYWORDS[requirement_name]
    else:
        standard_doc = requirement_name
        aliases = [requirement_name]

    # --------------------------------------------------
    # Alias Matching (Optimized for special characters)
    # --------------------------------------------------
    matched_aliases = []

    for alias in aliases:
        alias_clean = alias.strip().lower()
        if not alias_clean:
            continue

        # Context-aware boundaries for Bid Security vs Bid Security Declaration
        if standard_doc == "Bid Security" and alias_clean == "bid security":
            if re.search(r"\bbid\s+security\b(?!\s+declaration\b)", lower_page_text):
                matched_aliases.append(alias)
        elif standard_doc == "Bid Security" and alias_clean == "emd":
            if re.search(r"\bemd\b(?!\s+declaration\b)", lower_page_text):
                matched_aliases.append(alias)
        elif alias_clean.isalnum():
            # Alphanumeric uses word boundaries; symbols use broad substring checking.
            pattern = r"\b" + re.escape(alias_clean) + r"\b"
            if re.search(pattern, lower_page_text):
                matched_aliases.append(alias)
        else:
            if alias_clean in lower_page_text:
                matched_aliases.append(alias)

    alias_hits = len(matched_aliases)

    # --------------------------------------------------
    # Structural Anchors
    # --------------------------------------------------
    anchors = [
        "certificate", "registration", "declaration", "undertaking", 
        "proforma", "annexure", "authorization", "authorisation", 
        "bid security", "emd", "bank guarantee", "gst", "pan", 
        "oem", "manufacturer","shall submit",
        "shall furnish",
        "to be submitted",
        "upload",
        "enclose",
        "mandatory",
        "required",
        "along with the bid",
        "techno-commercial bid",
        "commercial bid"
    ]

    anchor_hits = []
    for anchor in anchors:
        if anchor in lower_page_text:
            anchor_hits.append(anchor)

    # --------------------------------------------------
    # Confidence Score Assignment
    # --------------------------------------------------
    confidence = 0.10

    if alias_hits >= 2:
        confidence = 0.95

    elif alias_hits == 1:
        confidence = 0.90

    elif len(anchor_hits) >= 2:
        confidence = 0.50

    elif len(anchor_hits) == 1:
        confidence = 0.30

    # Context-sensitive guard separating monetary Bid Security from Bid Security Declaration
    if standard_doc in ("Bid Security", "Bid Security Declaration"):
        declaration_context = bool(re.search(
            r"\bbid\s+security\s+declaration\b|\bemd\s+declaration\b|"
            r"\bearnest\s+money\s+(?:deposit\s+)?declaration\b|"
            r"\bin\s+lieu\s+of\s+(?:emd|bid\s+security|earnest\s+money)\b|\bbsd\b",
            lower_page_text,
        ))
        monetary_context = bool(re.search(
            r"\bdemand\s+draft\b|\bdd\s*(?:no|number|#)\b|\bpayment\s+receipt\b|"
            r"\bchallan\b|\butr\b|\bneft\b|\brtgs\b|\breceipt\s*(?:no|number|#)\b|"
            r"\btransaction\s*(?:id|ref|no)\b|\bbank\s+guarantee\b|\bbg\s*(?:no|number)\b",
            lower_page_text,
        ))

        if standard_doc == "Bid Security" and declaration_context and not monetary_context:
            confidence = min(confidence, 0.30)
        elif standard_doc == "Bid Security Declaration" and monetary_context and not declaration_context:
            confidence = min(confidence, 0.30)

    # Context-sensitive guard separating issued Bank Guarantee from notices, instructions, proformas, and sparse OCR
    if standard_doc == "Bank Guarantee":
        has_bg_number = bool(re.search(
            r"\b(?:bg|b\.g\.|bank\s+guarantee|guarantee)\s*(?:no\.?|number|#|ref\.?)\s*[:\-]?\s*"
            r"(?!(?:n/?a|nil|none|tbd|xxx+|_+|\[\s*|<\s*)\b)(?=[a-z0-9/\-]*\d)[a-z0-9/\-]{3,}",
            lower_page_text,
        ))
        has_issuing_bank = bool(re.search(
            r"\bissuing\s+bank\s*[:\-]\s*(?!(?:the|a|any|nationalized|scheduled|reputed|n/?a|nil|none|_+|\[\s*|<\s*)\b)[a-z][a-z0-9\s&.,\-]{2,}|"
            r"\b(?:state\s+bank\s+of\s+india|hdfc\s+bank|icici\s+bank|axis\s+bank|punjab\s+national\s+bank|"
            r"bank\s+of\s+baroda|canara\s+bank|union\s+bank|kotak\s+mahindra|indusind\s+bank|yes\s+bank|"
            r"idbi\s+bank|indian\s+bank|bank\s+of\s+india|central\s+bank\s+of\s+india|"
            r"ifsc\s*[:\-]?\s*[a-z]{4}0[a-z0-9]{6}|ifn\s*760cov|ifn\s*767cov|sfms)\b",
            lower_page_text,
        ))
        has_beneficiary = bool(re.search(
            r"\bbeneficiary\s*[:\-]\s*(?!(?:name|the\s+client|n/?a|nil|none|_+|\[\s*|<\s*)\b)[a-z0-9][a-z0-9\s&.,\-]{2,}|"
            r"\bin\s+favou?r\s+of\s+(?!(?:the\s+(?:owner|client|buyer|purchaser|employer|company|corporation)\b)|_+|\[\s*|<\s*)[a-z0-9][a-z0-9\s&.,\-]{2,}",
            lower_page_text,
        ))
        has_bg_amount = bool(re.search(
            r"\b(?:guarantee\s+amount|amount\s+guaranteed|sum\s+of|bg\s+amount|value\s+of\s+guarantee)\s*[:\-]?\s*(?:rs\.?|inr|₹)?\s*[0-9][0-9,\.]+|"
            r"(?:rs\.?|inr|₹)\s*[0-9][0-9,\.]+",
            lower_page_text,
        ))
        has_bg_validity = bool(re.search(
            r"\b(?:valid\s+(?:up\s*to|upto|till|until)|validity(?:\s+date)?|expiry\s+date|date\s+of\s+expiry|claim\s+(?:expiry\s+)?date)\s*[:\-]?\s*"
            r"(?:[0-9]{1,2}[/\-\.][0-9]{1,2}[/\-\.][0-9]{2,4}|[0-9]{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+[0-9]{2,4})",
            lower_page_text,
        ))
        bg_detail_count = sum([
            has_bg_number,
            has_issuing_bank,
            has_beneficiary,
            has_bg_amount,
            has_bg_validity,
        ])

        bg_negative_notice = bool(re.search(
            r"\bmissing\s+documents?\s+notice\b|\bintentionally\s+omitted\b|\bomitted\s+bank\s+guarantee\b|"
            r"\bbank\s+guarantee\s+(?:is\s+)?omitted\b|"
            r"\bbank\s+guarantee\s+(?:has\s+)?not\s+(?:been\s+)?(?:submitted|enclosed|furnished|attached|uploaded|provided|received)\b|"
            r"\b(?:required\s+)?bank\s+guarantee\s+(?:is\s+)?missing\b|"
            r"\b(?:not\s+(?:submitted|enclosed|furnished|attached|uploaded)|missing\s+(?:file|document)|omitted)\b[^\n.]{0,50}\bbank\s+guarantee\b|"
            r"\bbank\s+guarantee\b[^\n.]{0,50}\b(?:not\s+(?:submitted|enclosed|furnished|attached|uploaded)|is\s+missing|omitted)\b",
            lower_page_text,
        ))
        bg_instruction = bool(re.search(
            r"\b(?:the\s+)?(?:successful\s+)?bidder\s+shall\s+(?:submit|furnish|provide|execute|deposit)\b|"
            r"\brequired\s+to\s+(?:submit|furnish)\b|\bto\s+be\s+submitted\s+within\b|"
            r"\btender\s+(?:instruction|condition|clause|requirement)\b|\beligibility\s+criteria\b",
            lower_page_text,
        ))
        bg_proforma = bool(re.search(
            r"\bproforma\b|\bspecimen\b|\bblank\s+format\b|\bsample\s+format\b|\bformat\s+of\s+bank\s+guarantee\b|"
            r"\[insert[^\]]*\]|\[name\s+of\s+bank\]|<\s*(?:bank|amount|date|beneficiary|bg)[^>]*>",
            lower_page_text,
        ))
        has_blank_underscores = bool(re.search(
            r"(?:bg|bank\s+guarantee|guarantee|amount|bank|valid|date|beneficiary)[^\n]{0,25}[:\-]\s*_{4,}",
            lower_page_text,
        ))

        has_strong_issued_bg = has_bg_number and bg_detail_count >= 3 and not bg_proforma
        if has_strong_issued_bg:
            # Preserve recognition even if an unrelated negative phrase appears elsewhere on the same page.
            confidence = max(confidence, 0.90)
        elif bg_negative_notice or bg_instruction or bg_proforma or has_blank_underscores:
            confidence = min(confidence, 0.30)
        elif alias_hits >= 1 or (re.search(r"\bbg\b", lower_page_text) and bg_detail_count >= 1):
            # Sparse OCR Bank Guarantee without full details -> route to AI / manual review (0.50-0.89).
            confidence = 0.60
        else:
            confidence = min(confidence, 0.30)

    evidence = page_text[:250].replace("\n", " ")

    return {
        "requirement": requirement_name,
        "standard_name": standard_doc,
        "is_candidate": confidence >= 0.25,
        "confidence_score": confidence,
        "matched_keywords": matched_aliases,
        "matched_anchor_words": anchor_hits,
        "evidence_snippet": evidence
    }