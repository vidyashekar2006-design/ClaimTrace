"""
ClaimTrace Claim-Aware Query Generator
--------------------------------------

Generates multiple investigation queries from a user claim.

The goal is to retrieve direct evidence instead of relying only
on the exact wording of the original claim.
"""

from __future__ import annotations

import re


def _clean_claim(claim: str) -> str:
    """Normalize whitespace and remove unnecessary punctuation."""

    claim = str(claim).strip()

    claim = re.sub(
        r"\s+",
        " ",
        claim,
    )

    return claim


def _remove_trailing_punctuation(
    text: str,
) -> str:
    """Remove punctuation from the end of a query."""

    return text.rstrip(
        " .?!,:;"
    )


def generate_investigation_queries(
    claim: str,
    max_queries: int = 5,
) -> list[str]:
    """
    Generate multiple search queries for investigating a claim.

    Strategy:
    1. Original claim.
    2. Claim with words such as current/latest.
    3. Entity-focused versions.
    4. Shorter keyword-focused versions.

    The original claim is always included.
    """

    claim = _clean_claim(claim)

    if not claim:
        return []

    base_claim = (
        _remove_trailing_punctuation(
            claim
        )
    )

    queries: list[str] = []

    def add_query(query: str) -> None:

        query = _clean_claim(query)

        if (
            query
            and query.lower()
            not in [
                item.lower()
                for item in queries
            ]
        ):
            queries.append(query)

    # --------------------------------------------------
    # 1. Original claim
    # --------------------------------------------------

    add_query(base_claim)

    # --------------------------------------------------
    # 2. Current / latest factual version
    # --------------------------------------------------

    add_query(
        f"{base_claim} current"
    )

    # --------------------------------------------------
    # 3. Remove common linking verbs
    # --------------------------------------------------

    simplified = re.sub(
        r"\b(is|are|was|were|has|have|had)\b",
        " ",
        base_claim,
        flags=re.IGNORECASE,
    )

    simplified = _clean_claim(
        simplified
    )

    if simplified:
        add_query(
            simplified
        )

    # --------------------------------------------------
    # 4. Handle common "X is Y" claims
    # --------------------------------------------------

    match = re.match(
        r"^(.+?)\s+(?:is|are|was|were)\s+(.+)$",
        base_claim,
        flags=re.IGNORECASE,
    )

    if match:

        subject = (
            match.group(1).strip()
        )

        predicate = (
            match.group(2).strip()
        )

        # Subject-focused query.
        add_query(
            f"{subject} current position"
        )

        # Predicate-focused query.
        add_query(
            f"{predicate} current"
        )

    # --------------------------------------------------
    # 5. Return requested number
    # --------------------------------------------------

    return queries[:max_queries]


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    test_claim = (
        "Narendra Modi is chief minister of Karnataka"
    )

    print("\nClaim:\n")

    print(test_claim)

    print(
        "\nGenerated investigation queries:\n"
    )

    queries = (
        generate_investigation_queries(
            test_claim
        )
    )

    for index, query in enumerate(
        queries,
        start=1,
    ):

        print(
            f"{index}. {query}"
        )