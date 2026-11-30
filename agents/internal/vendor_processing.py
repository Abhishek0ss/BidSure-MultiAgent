import os
import re

from agents.internal.pdf_processing import extract_pdf_pages
from agents.internal.evidence_verification import (
    apply_cross_document_checks,
    check_document,
    _assess_page_readability,
    _assess_document_support,
    _extract_verbatim_evidence,
    _is_evidence_grounded,
)
from agents.internal.document_aliases import normalize_document_name
from agents.internal.document_keywords import DOCUMENT_KEYWORDS
from agents.internal.document_matching import match_page_for_document


def _is_nonempty_garbled_scan(text: str) -> bool:
    """True only when a page has substantial non-empty OCR characters yet fails readability."""
    stripped = re.sub(r"\s+", "", text or "")
    return len(stripped) >= 15


def _garbled_page_could_match(item: dict, requirement: str) -> tuple[bool, bool]:
    """
    Check whether a corrupted OCR page plausibly relates to requirement
    (via de-leetspeak text or filename keywords) vs another specific requirement.
    Returns (matches_target, matches_other_specific_doc).
    """
    std_req = normalize_document_name(requirement) or requirement
    deleet_map = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
    approx_text = item["lower"].translate(deleet_map)
    approx_text = re.sub(r"[^a-z0-9\s]", " ", approx_text)
    approx_combined = f"{item['file'].lower()} {approx_text}"

    def _hits_category(cat_key: str) -> bool:
        for kw in DOCUMENT_KEYWORDS.get(cat_key, [cat_key.lower()]):
            kc = kw.strip().lower()
            if len(kc) >= 3 and re.search(r"\b" + re.escape(kc) + r"\b", approx_combined):
                return True
        return False

    matches_target = _hits_category(std_req)
    matches_other = any(
        _hits_category(other_key)
        for other_key in DOCUMENT_KEYWORDS
        if other_key != std_req
    )
    return matches_target, matches_other


def process_vendor(vendor_folder, required_documents, tender_deadline=None):
    """
    Fast vendor processing.

    Strategy
    --------
    1. Read each PDF only once.
    2. Build page index.
    3. Use regex matcher first.
    4. Only call LLM for uncertain pages.
    """

    results = {}

    pdf_files = [
        f for f in os.listdir(vendor_folder)
        if f.lower().endswith(".pdf")
    ]

    page_map = []

    # Read every PDF once
    for pdf_file in pdf_files:

        pdf_path = os.path.join(vendor_folder, pdf_file)

        pages = extract_pdf_pages(pdf_path)

        for page in pages:

            text = page["text"] or ""

            page_map.append({
                "file": pdf_file,
                "page": page["page"],
                "text": text,
                "lower": text.lower()
            })

    # -----------------------------
    # Evaluate every requirement
    # -----------------------------
    for requirement in required_documents:

        results[requirement] = {
            "status": "Missing",
            "file": "",
            "page": "",
            "evidence": "",
            "decision_method": "Deterministic",
            "reason": (
                "No vendor PDF files were found for evaluation."
                if not page_map
                else "No uploaded vendor page matched the required document rules or passed verification."
            ),
            "confidence_percentage": None,
            "manual_review_required": False,
        }

        regex_candidates = []
        ai_candidates = []
        unreadable_candidate = None
        attributed_unreadable = None
        unattributed_unreadable = None

        # Pass 1 : Regex / keyword matching
        for item in page_map:

            try:

                candidate = match_page_for_document(
                    item["text"],
                    requirement,
                    item["lower"]
                )

                score = candidate["confidence_score"]
                is_readable, readability_reason = _assess_page_readability(item["text"])
                support_level, support_reason = (
                    _assess_document_support(item["text"], requirement, reference_date=tender_deadline)
                    if tender_deadline is not None
                    else _assess_document_support(item["text"], requirement)
                )

                if score >= 0.90:
                    if not is_readable:
                        if attributed_unreadable is None:
                            attributed_unreadable = {
                                "status": "unreadable",
                                "file": item["file"],
                                "page": item["page"],
                                "evidence": _extract_verbatim_evidence(item["text"]),
                                "decision_method": "Human review required",
                                "reason": f"Unreadable OCR text ({readability_reason}); manual review required.",
                                "confidence_percentage": None,
                                "manual_review_required": True,
                            }
                    elif support_level == "conflict_or_negative":
                        continue
                    elif support_level in ("ambiguous", "none"):
                        ai_candidates.append((0.60, item))
                    else:
                        regex_candidates.append(
                            (
                                score,
                                item,
                                candidate,
                                support_reason,
                            )
                        )

                elif score >= 0.50:
                    if not is_readable:
                        if _is_nonempty_garbled_scan(item["text"]) and attributed_unreadable is None:
                            attributed_unreadable = {
                                "status": "unreadable",
                                "file": item["file"],
                                "page": item["page"],
                                "evidence": _extract_verbatim_evidence(item["text"]),
                                "decision_method": "Human review required",
                                "reason": f"Unreadable OCR text ({readability_reason}); manual review required.",
                                "confidence_percentage": None,
                                "manual_review_required": True,
                            }
                    elif support_level != "conflict_or_negative":
                        ai_candidates.append(
                            (
                                score,
                                item
                            )
                        )

                else:
                    # Below 0.50: rescue only non-empty corrupted scans that could belong to this requirement.
                    if not is_readable and _is_nonempty_garbled_scan(item["text"]):
                        matches_target, matches_other = _garbled_page_could_match(item, requirement)
                        if matches_target and attributed_unreadable is None:
                            attributed_unreadable = {
                                "status": "unreadable",
                                "file": item["file"],
                                "page": item["page"],
                                "evidence": _extract_verbatim_evidence(item["text"]),
                                "decision_method": "Human review required",
                                "reason": f"Corrupted OCR text plausibly related to {requirement} ({readability_reason}); manual review required.",
                                "confidence_percentage": None,
                                "manual_review_required": True,
                            }
                        elif not matches_target and not matches_other and unattributed_unreadable is None:
                            unattributed_unreadable = {
                                "status": "unreadable",
                                "file": item["file"],
                                "page": item["page"],
                                "evidence": _extract_verbatim_evidence(item["text"]),
                                "decision_method": "Human review required",
                                "reason": f"Unattributed unreadable OCR page ({readability_reason}); manual review required.",
                                "confidence_percentage": None,
                                "manual_review_required": True,
                            }

            except Exception:
                continue

        unreadable_candidate = attributed_unreadable or unattributed_unreadable

        # High confidence match found
        if regex_candidates:

            regex_candidates.sort(
                key=lambda x: x[0],
                reverse=True
            )

            best_score, page, candidate, best_support_reason = regex_candidates[0]

            # FIX 1: Extract evidence using keys from document_matcher.py
            evidence_text = candidate.get("evidence_snippet", "")
            if not evidence_text:
                evidence_text = ", ".join(candidate.get("matched_keywords", []))

            matched_kws = [str(k) for k in candidate.get("matched_keywords", []) if k]
            det_reason = best_support_reason or (
                f"Matched deterministic document keywords: {', '.join(matched_kws[:4])}."
                if matched_kws
                else "Matched deterministic document rules."
            )

            # FIX 2: Bind using 'requirement' key to maintain loop mapping dictionary integrity
            results[requirement] = {
                "status": "Present",
                "file": page["file"],
                "page": page["page"],
                "evidence": evidence_text.strip(),
                "decision_method": "Deterministic",
                "reason": det_reason,
                "confidence_percentage": int(round(best_score * 100)),
                "manual_review_required": False,
            }

            continue
        # ----------------------------------------
        # Pass 2 : AI verification on best candidate pages
        # ----------------------------------------

        # Sort by confidence (highest first)
        ai_candidates.sort(
            key=lambda x: x[0],
            reverse=True
        )

        # Limit AI verification to top 3 readable candidate pages
        ai_candidates = ai_candidates[:3]
        pass2_unreadable = None

        for score, item in ai_candidates:

            try:
                is_readable, readability_reason = _assess_page_readability(item["text"])
                support_level, support_reason = (
                    _assess_document_support(item["text"], requirement, reference_date=tender_deadline)
                    if tender_deadline is not None
                    else _assess_document_support(item["text"], requirement)
                )

                if not is_readable:
                    if pass2_unreadable is None:
                        pass2_unreadable = {
                            "status": "unreadable",
                            "file": item["file"],
                            "page": item["page"],
                            "evidence": _extract_verbatim_evidence(item["text"]),
                            "decision_method": "Human review required",
                            "reason": f"Unreadable OCR text ({readability_reason}); manual review required.",
                            "confidence_percentage": None,
                            "manual_review_required": True,
                        }
                    continue

                if support_level == "conflict_or_negative":
                    continue

                response = (
                    check_document(
                        requirement,
                        item["text"],
                        reference_date=tender_deadline,
                    )
                    if tender_deadline is not None
                    else check_document(requirement, item["text"])
                )

                ai_status = str(response.get("status", "")).strip().lower()
                raw_verified = bool(response.get("verified", False) or ai_status == "verified")
                has_conf_key = "confidence_percentage" in response
                try:
                    conf_pct = int(response.get("confidence_percentage", 100 if not has_conf_key else 0))
                except Exception:
                    conf_pct = 0

                snippet = str(response.get("evidence_snippet", "") or "").strip()
                snippet_grounded = (not snippet) or _is_evidence_grounded(snippet, item["text"])
                llm_reason = str(response.get("reasoning", "") or "").strip()

                is_verified = (
                    raw_verified
                    and snippet_grounded
                    and conf_pct >= 75
                    and support_level in ("strong", "supported")
                )

                if is_verified:

                    results[requirement] = {
                        "status": "Present",
                        "file": item["file"],
                        "page": item["page"],
                        "evidence": snippet or _extract_verbatim_evidence(item["text"]),
                        "decision_method": "LLM-assisted",
                        "reason": llm_reason or support_reason or "Supporting evidence passed LLM and deterministic grounding verification.",
                        "confidence_percentage": conf_pct if has_conf_key else None,
                        "manual_review_required": False,
                    }

                    # Stop after first verified page
                    break

                if pass2_unreadable is None and (
                    ai_status == "unreadable"
                    or support_level == "ambiguous"
                    or (raw_verified and support_level in ("strong", "supported") and (not snippet_grounded or conf_pct < 75))
                ):
                    if ai_status == "unreadable" and llm_reason:
                        unreadable_reason = llm_reason
                    elif support_level == "ambiguous":
                        unreadable_reason = support_reason or "Readable text with ambiguous or insufficient category evidence; manual review required."
                    else:
                        unreadable_reason = "LLM verification did not meet grounding or confidence thresholds; manual review required."

                    pass2_unreadable = {
                        "status": "unreadable",
                        "file": item["file"],
                        "page": item["page"],
                        "evidence": snippet if (snippet and snippet_grounded) else _extract_verbatim_evidence(item["text"]),
                        "decision_method": "Human review required",
                        "reason": unreadable_reason,
                        "confidence_percentage": conf_pct if (has_conf_key and conf_pct > 0) else None,
                        "manual_review_required": True,
                    }

            except Exception:
                continue

        final_unreadable = pass2_unreadable or unreadable_candidate
        if results[requirement]["status"] == "Missing" and final_unreadable is not None:
            results[requirement] = final_unreadable

    apply_cross_document_checks(page_map, results)
    return results