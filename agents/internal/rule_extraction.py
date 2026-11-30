import re
from agents.internal.document_aliases import DOCUMENT_ALIASES

# Comprehensive production list of mandatory indicator phrases
MANDATORY_WORDS = [
    r"shall\s+submit", 
    r"must\s+submit", 
    r"shall\s+furnish", 
    r"must\s+furnish",
    r"must\s+be\s+furnished",
    r"shall\s+provide",
    r"must\s+provide",
    r"required\s+to\s+sign",
    r"to\s+be\s+submitted", 
    r"to\s+be\s+uploaded", 
    r"shall\s+upload",
    r"\bupload\b", 
    r"\benclose\b", 
    r"\battach\b",
    r"along\s+with\s+the\s+bid",
    r"mandatorily\s+required",
    r"(?<!not\s)\bmandatory\b"
]

# Pre-compile the mandatory pattern check for execution speed
MANDATORY_REGEX = re.compile("|".join(MANDATORY_WORDS), re.IGNORECASE)

# Pre-compile aliases sorted longest-first so compound names take precedence over sub-phrases
_SORTED_ALIAS_PATTERNS = sorted(
    [
        (
            len(alias.strip()),
            canonical_name,
            re.compile(r"\b" + re.escape(alias.strip().lower()) + r"\b"),
        )
        for canonical_name, aliases in DOCUMENT_ALIASES.items()
        for alias in aliases
        if alias.strip()
    ],
    key=lambda item: item[0],
    reverse=True,
)

def split_into_sentences(text):
    """
    Splits text into actual sentences safely without breaking on common 
    abbreviations like 'i.e.', 'e.g.', 'Co.', or decimal points.
    """
    # Tokenizes sentences by looking for updates followed by whitespace and capital letters
    sentence_end = re.compile(r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\n)\s+(?=[A-Z0-9])')
    return [s.strip() for s in sentence_end.split(text) if s.strip()]

def extract_candidates(text):
    """
    Extracts canonical document names matching patterns inside valid target lines,
    ensuring no duplicate extractions per sentence block.
    """
    candidates = []
    sentences = split_into_sentences(text)

    for sentence in sentences:
        # 1. Look for mandatory structural language using regex bounds
        if not MANDATORY_REGEX.search(sentence):
            continue

        # Track what canonical documents and character spans we matched in *this specific sentence*
        found_in_sentence = set()
        covered_spans = []
        sentence_lower = sentence.lower()
        cleaned_evidence = re.sub(r'\s+', ' ', sentence).strip()

        # 2. Match longest aliases first using word boundaries and skip overlapping sub-spans
        for _, canonical_name, alias_pattern in _SORTED_ALIAS_PATTERNS:
            if canonical_name in found_in_sentence:
                continue

            for match in alias_pattern.finditer(sentence_lower):
                start, end = match.span()
                if any(start < cov_end and end > cov_start for cov_start, cov_end in covered_spans):
                    continue
                candidates.append({
                    "document_name": canonical_name,
                    "evidence": cleaned_evidence
                })
                found_in_sentence.add(canonical_name)
                covered_spans.append((start, end))
                break

    return candidates