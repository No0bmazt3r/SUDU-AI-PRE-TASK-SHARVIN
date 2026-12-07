"""Text, SKU code, unit, and category normalization utilities."""

from __future__ import annotations

import re

_UNICODE_DASHES = re.compile(r"[\u2010\u2011\u2012\u2013\u2014\u2015\u2212]")
_WHITESPACE = re.compile(r"\s+")
_ALNUM_GROUPS = re.compile(r"[a-z0-9]+(?:\.[0-9]+[a-z]*)*")
_ALPHA_NUM_SPLIT = re.compile(r"([a-z]+)|([0-9]+(?:\.[0-9]+)?)")

STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "at",
        "by",
        "for",
        "from",
        "in",
        "is",
        "of",
        "on",
        "or",
        "the",
        "to",
        "with",
    }
)


def normalize_text(text: str) -> str:
    """Lowercase, normalize unicode dashes to ASCII hyphen, and collapse whitespace."""
    cleaned = _UNICODE_DASHES.sub("-", text or "")
    cleaned = _WHITESPACE.sub(" ", cleaned.strip().lower())
    return cleaned


def normalize_code(code: str) -> str:
    """Normalize SKU codes by stripping whitespace, fixing dashes, and lowercasing."""
    return normalize_text(code).replace(" ", "")


def squash_alnum(text: str) -> str:
    """Remove all non-alphanumeric characters after lowercase normalization."""
    return re.sub(r"[^a-z0-9]+", "", normalize_text(text))


def normalize_category(category: str) -> str:
    """Unify known category naming drift such as 'Electrical' vs 'Electricals'."""
    norm = normalize_text(category)
    if norm in {"electrical", "electricals"}:
        return "electrical"
    return norm


def _canonical_number(token: str) -> str:
    """Normalize trailing .0 on decimal numbers (e.g. '6.0' -> '6')."""
    if "." in token:
        whole, frac = token.split(".", 1)
        if frac.strip("0") == "":
            return whole
    return token


def tokenize(text: str, *, drop_stopwords: bool = True) -> list[str]:
    """Tokenize text while fixing trailing punctuation and unit/number boundaries.

    Examples:
        '6.0mm' -> ['6.0mm', '6', 'mm', '6mm']
        '18W'   -> ['18w', '18', 'w']
        'calibrated.' -> ['calibrated']
    """
    norm = normalize_text(text)
    raw_chunks = _ALNUM_GROUPS.findall(norm)
    tokens: list[str] = []
    seen_order: list[str] = []

    for chunk in raw_chunks:
        parts = [m.group(0) for m in _ALPHA_NUM_SPLIT.finditer(chunk)]
        expanded: list[str] = [chunk]
        if len(parts) > 1:
            canon_parts = [_canonical_number(p) for p in parts]
            expanded.extend(canon_parts)
            joined = "".join(canon_parts)
            if joined != chunk:
                expanded.append(joined)
        elif "." in chunk:
            expanded.append(_canonical_number(chunk))

        for tok in expanded:
            if drop_stopwords and tok in STOPWORDS:
                continue
            tokens.append(tok)

    # Deduplicate while preserving order for stable representations
    seen: set[str] = set()
    for tok in tokens:
        if tok not in seen:
            seen_order.append(tok)
            seen.add(tok)
    return seen_order


def dedupe_description(text: str) -> str:
    """Collapse exact repeated paragraphs/chunks in dirty product descriptions."""
    cleaned = _WHITESPACE.sub(" ", (text or "").strip())
    if len(cleaned) < 200:
        return cleaned
    # Detect large repeated halves (e.g. P-0061 Gate Valve)
    mid = len(cleaned) // 2
    anchor = cleaned[mid : mid + 80]
    if anchor:
        first_idx = cleaned.find(anchor)
        second_idx = cleaned.find(anchor, first_idx + 1)
        if first_idx != -1 and second_idx != -1:
            # Check if the suffix starting at an earlier sentence repeats
            prefix = cleaned[:second_idx].strip()
            if len(prefix) > 100:
                return prefix
    return cleaned
