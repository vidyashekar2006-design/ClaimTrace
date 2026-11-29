"""
ClaimTrace Claim Decomposition
------------------------------
Conservative, rule-based decomposition of clearly compound claims.

This module does not invent facts or use an LLM. It only splits clauses
when an explicit connector separates two clauses that each appear to
contain a predicate. Ambiguous claims remain intact.
"""
from __future__ import annotations

import re
from typing import Any

_CONNECTORS = re.compile(r"\s*(?:;\s*|,\s*(?:and|but|while|whereas)\s+|\s+(?:and|but|while|whereas)\s+)", re.IGNORECASE)
_PREDICATE = re.compile(
    r"\b(?:am|is|are|was|were|be|been|being|has|have|had|"
    r"can|could|will|would|should|may|might|must|do|does|did|"
    r"contains?|includes?|produces?|causes?|founded|located|"
    r"serves?|became|won|reached|increased|decreased|"
    r"runs?|operates?|announced|released|launched|recorded)\b",
    re.IGNORECASE,
)

def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip(" \t\r\n,;.")

def decompose_claim(claim: str) -> dict[str, Any]:
    """Return the original claim and independently checkable clauses."""
    original = _normalise(claim)
    if not original:
        return {
            "original_claim": original,
            "subclaims": [],
            "is_compound": False,
            "method": "conservative_rule_based",
            "reason": "empty_claim",
        }

    # Split only at explicit clause connectors. Keep a claim intact if
    # either side does not look like a complete predicate-bearing clause.
    pieces = [_normalise(p) for p in _CONNECTORS.split(original) if _normalise(p)]
    if len(pieces) <= 1:
        pieces = [original]

    # Avoid treating simple coordinated subjects/objects as separate claims.
    if len(pieces) > 1 and all(_PREDICATE.search(p) for p in pieces):
        subclaims = pieces
        reason = "explicit_connectors_between_predicate_clauses"
    else:
        subclaims = [original]
        reason = "no_unambiguous_clause_boundary"

    # Deduplicate without changing order; fall back to original if needed.
    seen = set()
    unique = []
    for piece in subclaims:
        key = piece.casefold()
        if key not in seen:
            unique.append(piece)
            seen.add(key)
    if not unique:
        unique = [original]

    return {
        "original_claim": original,
        "subclaims": [
            {"id": f"SC-{i:02d}", "text": text}
            for i, text in enumerate(unique, start=1)
        ],
        "is_compound": len(unique) > 1,
        "method": "conservative_rule_based",
        "reason": reason,
    }
