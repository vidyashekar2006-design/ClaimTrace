"""
ClaimTrace Open-Domain Verification Pipeline

Flow:

Claim
    ->
Live web retrieval
    ->
Document processing
    ->
Hybrid evidence ranking
    ->
NLI verification
    ->
Individual + combined evidence aggregation
    ->
Final verdict
"""

from typing import Any, Dict, List

from src.open_domain_retrieval import (
    retrieve_open_domain_evidence,
)

from src.verification import (
    LABEL_SUPPORTED,
    LABEL_REFUTED,
    LABEL_NEI,
    TransformerNLIVerifier,
)


# ============================================================
# DISPLAY LABEL
# ============================================================

def _display_verdict(label: str) -> str:
    """Convert internal labels into user-friendly labels."""

    if label == LABEL_NEI:
        return "NOT ENOUGH INFO"

    return label


# ============================================================
# EMPTY RESULT
# ============================================================

def _empty_result(
    claim: str,
    evidence: List[Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    """Return a standard NOT ENOUGH INFO result."""

    return {
        "claim": claim,
        "label": LABEL_NEI,
        "verdict": LABEL_NEI,
        "display_verdict": "NOT ENOUGH INFO",
        "confidence": 1.0,
        "probabilities": {
            LABEL_SUPPORTED: 0.0,
            LABEL_REFUTED: 0.0,
            LABEL_NEI: 1.0,
        },
        "evidence": evidence or [],
        "evidence_verification": [],
    }


# ============================================================
# SAFE PROBABILITY HELPER
# ============================================================

def _get_probability(
    result: Dict[str, Any],
    label: str,
) -> float:
    """Safely extract a probability for a label."""

    probabilities = result.get(
        "probabilities",
        {},
    )

    value = probabilities.get(
        label,
        0.0,
    )

    try:
        return float(value)
    except (
        TypeError,
        ValueError,
    ):
        return 0.0


# ============================================================
# BUILD SAFE COMBINED EVIDENCE
# ============================================================

def _build_combined_evidence(
    evidence_texts: List[str],
    max_characters: int = 1400,
) -> str:
    """
    Combine evidence passages while keeping the text short enough
    for transformer NLI models.

    Evidence is added in retrieval-ranked order.

    A character limit is used because passing all retrieved
    passages together can exceed the transformer's maximum
    sequence length.
    """

    combined_parts: List[str] = []
    current_length = 0

    for text in evidence_texts:

        text = str(text).strip()

        if not text:
            continue

        # Account for a separating space between passages.
        separator_length = (
            1 if combined_parts else 0
        )

        remaining = (
            max_characters
            - current_length
            - separator_length
        )

        if remaining <= 0:
            break

        # If the whole passage fits, use it.
        if len(text) <= remaining:

            combined_parts.append(
                text
            )

            current_length += (
                len(text)
                + separator_length
            )

            continue

        # Otherwise truncate safely.
        truncated = text[:remaining]

        # Avoid cutting a word in half.
        last_space = truncated.rfind(" ")

        if last_space > 0:
            truncated = truncated[:last_space]

        truncated = truncated.strip()

        if truncated:
            combined_parts.append(
                truncated
            )

        break

    return " ".join(
        combined_parts
    )


# ============================================================
# FINAL VERDICT SELECTION
# ============================================================

def _select_final_verdict(
    individual_results: List[Dict[str, Any]],
    combined_result: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Select the strongest meaningful verdict.

    Strategy:

    1. Check individual evidence passages.
    2. Check the combined evidence.
    3. Use strong SUPPORT or REFUTATION when available.
    4. Return NEI only when evidence is insufficient.
    """

    support_scores: List[float] = []
    refute_scores: List[float] = []
    nei_scores: List[float] = []

    # --------------------------------------------------------
    # Individual evidence results
    # --------------------------------------------------------

    for result in individual_results:

        support_scores.append(
            _get_probability(
                result,
                LABEL_SUPPORTED,
            )
        )

        refute_scores.append(
            _get_probability(
                result,
                LABEL_REFUTED,
            )
        )

        nei_scores.append(
            _get_probability(
                result,
                LABEL_NEI,
            )
        )

    # --------------------------------------------------------
    # Combined evidence result
    # --------------------------------------------------------

    support_scores.append(
        _get_probability(
            combined_result,
            LABEL_SUPPORTED,
        )
    )

    refute_scores.append(
        _get_probability(
            combined_result,
            LABEL_REFUTED,
        )
    )

    nei_scores.append(
        _get_probability(
            combined_result,
            LABEL_NEI,
        )
    )

    strongest_support = max(
        support_scores,
        default=0.0,
    )

    strongest_refute = max(
        refute_scores,
        default=0.0,
    )

    strongest_nei = max(
        nei_scores,
        default=0.0,
    )

    # --------------------------------------------------------
    # Strong REFUTATION
    # --------------------------------------------------------

    if (
        strongest_refute >= 0.70
        and strongest_refute > strongest_support
    ):
        return {
            "label": LABEL_REFUTED,
            "confidence": strongest_refute,
        }

    # --------------------------------------------------------
    # Strong SUPPORT
    # --------------------------------------------------------

    if (
        strongest_support >= 0.50
        and strongest_support > strongest_refute
    ):
        return {
            "label": LABEL_SUPPORTED,
            "confidence": strongest_support,
        }

    # --------------------------------------------------------
    # Compare support vs refutation
    # --------------------------------------------------------

    if (
        strongest_support > strongest_nei
        and strongest_support > strongest_refute
    ):
        return {
            "label": LABEL_SUPPORTED,
            "confidence": strongest_support,
        }

    if (
        strongest_refute > strongest_nei
        and strongest_refute > strongest_support
    ):
        return {
            "label": LABEL_REFUTED,
            "confidence": strongest_refute,
        }

    # --------------------------------------------------------
    # Default: insufficient evidence
    # --------------------------------------------------------

    return {
        "label": LABEL_NEI,
        "confidence": strongest_nei,
    }


# ============================================================
# BUILD FINAL PROBABILITIES
# ============================================================

def _build_final_probabilities(
    label: str,
    confidence: float,
) -> Dict[str, float]:
    """
    Build a normalized probability dictionary for the final result.
    """

    confidence = max(
        0.0,
        min(float(confidence), 1.0),
    )

    probabilities = {
        LABEL_SUPPORTED: 0.0,
        LABEL_REFUTED: 0.0,
        LABEL_NEI: 0.0,
    }

    probabilities[label] = confidence

    remaining = 1.0 - confidence

    other_labels = [
        item
        for item in probabilities
        if item != label
    ]

    if other_labels:

        split = remaining / len(
            other_labels
        )

        for item in other_labels:
            probabilities[item] = split

    return probabilities


# ============================================================
# MAIN OPEN-DOMAIN PIPELINE
# ============================================================

def verify_open_domain_claim(
    claim: str,
    top_k: int = 5,
    retrieval_method: str = "hybrid",
) -> Dict[str, Any]:
    """
    Complete ClaimTrace open-domain verification pipeline.

    Flow:

        Claim
          ->
        Live web retrieval
          ->
        Document processing
          ->
        Hybrid evidence ranking
          ->
        Individual NLI verification
          +
        Safe combined evidence verification
          ->
        Final verdict
    """

    # --------------------------------------------------------
    # Validate claim
    # --------------------------------------------------------

    claim = str(claim).strip()

    if not claim:
        return _empty_result(
            claim,
        )

    # --------------------------------------------------------
    # Retrieve live evidence
    # --------------------------------------------------------

    evidence_results = (
        retrieve_open_domain_evidence(
            claim=claim,
            top_k=top_k,
            method=retrieval_method,
        )
    )

    if not evidence_results:
        return _empty_result(
            claim,
        )

    # --------------------------------------------------------
    # Extract valid evidence text
    # --------------------------------------------------------

    evidence_texts = [
        str(
            result.get(
                "text",
                "",
            )
        ).strip()
        for result in evidence_results
        if str(
            result.get(
                "text",
                "",
            )
        ).strip()
    ]

    if not evidence_texts:
        return _empty_result(
            claim,
            evidence_results,
        )

    # --------------------------------------------------------
    # Initialize verifier
    # --------------------------------------------------------

    verifier = TransformerNLIVerifier()

    # --------------------------------------------------------
    # Verify individual evidence passages
    # --------------------------------------------------------

    individual_results: List[
        Dict[str, Any]
    ] = []

    for evidence_text in evidence_texts:

        result = verifier.verify_pair(
            claim=claim,
            evidence=evidence_text,
        )

        individual_results.append(
            {
                "evidence": evidence_text,
                **result,
            }
        )

    # --------------------------------------------------------
    # Build SAFE combined evidence
    #
    # This prevents exceeding the transformer's
    # maximum sequence length.
    # --------------------------------------------------------

    combined_evidence = (
        _build_combined_evidence(
            evidence_texts,
            max_characters=1400,
        )
    )

    # --------------------------------------------------------
    # Verify combined evidence
    # --------------------------------------------------------

    if combined_evidence:

        combined_result = verifier.verify_pair(
            claim=claim,
            evidence=combined_evidence,
        )

    else:

        combined_result = {
            "label": LABEL_NEI,
            "verdict": LABEL_NEI,
            "confidence": 1.0,
            "probabilities": {
                LABEL_SUPPORTED: 0.0,
                LABEL_REFUTED: 0.0,
                LABEL_NEI: 1.0,
            },
        }

    # --------------------------------------------------------
    # Select final verdict
    # --------------------------------------------------------

    final_selection = (
        _select_final_verdict(
            individual_results=individual_results,
            combined_result=combined_result,
        )
    )

    label = final_selection["label"]

    confidence = float(
        final_selection["confidence"]
    )

    # --------------------------------------------------------
    # Final probabilities
    # --------------------------------------------------------

    final_probabilities = (
        _build_final_probabilities(
            label,
            confidence,
        )
    )

    # --------------------------------------------------------
    # Return final result
    # --------------------------------------------------------

    return {
        "claim": claim,

        "label": label,

        "verdict": label,

        "display_verdict": (
            _display_verdict(label)
        ),

        "confidence": confidence,

        "probabilities": (
            final_probabilities
        ),

        "evidence": evidence_results,

        "evidence_verification": (
            individual_results
        ),

        "combined_evidence_verification": {
            "evidence": combined_evidence,
            **combined_result,
        },

        "retrieval_method": (
            retrieval_method
        ),
    }