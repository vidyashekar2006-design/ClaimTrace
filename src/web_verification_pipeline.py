
"""
ClaimTrace Web Verification Pipeline
------------------------------------
Investigates factual claims using live web evidence and an NLI model.

Pipeline:
1. Retrieve relevant evidence from the web.
2. Verify each evidence passage against the claim.
3. Aggregate NLI probabilities by source domain.
4. Handle conflicting or insufficient evidence conservatively.
5. Return a structured report for the Streamlit interface.

Important:
NLI confidence is a model score, not a calibrated probability
that a claim is objectively true.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

from src.verification import (
    LABEL_SUPPORTED,
    LABEL_REFUTED,
    LABEL_NEI,
    TransformerNLIVerifier,
)

from src.web_evidence_pipeline import retrieve_web_evidence
from src.claim_decomposer import decompose_claim


_SHARED_VERIFIER = None


def _get_shared_verifier():
    """Load the NLI model once per Python process and reuse it."""
    global _SHARED_VERIFIER
    if _SHARED_VERIFIER is None:
        _SHARED_VERIFIER = TransformerNLIVerifier(
            model_name="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
        )
    return _SHARED_VERIFIER



# ---------------------------------------------------------
# DISPLAY HELPERS
# ---------------------------------------------------------

def display_verdict(label: str) -> str:
    """Convert internal labels into user-friendly verdicts."""

    if label == LABEL_SUPPORTED:
        return "SUPPORTED"

    if label == LABEL_REFUTED:
        return "REFUTED"

    return "NOT ENOUGH INFO"


def get_probability(
    result: dict[str, Any],
    label: str,
) -> float:
    """Safely retrieve an NLI probability."""

    probabilities = result.get("probabilities", {})

    if not isinstance(probabilities, dict):
        return 0.0

    try:
        value = float(probabilities.get(label, 0.0))

        if value < 0.0 or value > 1.0:
            return 0.0

        return value

    except (TypeError, ValueError):
        return 0.0


# ---------------------------------------------------------
# SOURCE DOMAIN EXTRACTION
# ---------------------------------------------------------

def get_source_domain(result: dict[str, Any]) -> str:
    """Extract a normalized domain from an evidence result."""

    url = result.get("url", "")

    try:
        domain = urlparse(url).netloc.lower()
        domain = domain.removeprefix("www.")

        if domain:
            return domain

    except (TypeError, ValueError):
        pass

    source = result.get("source", "")

    if source:
        return str(source).strip().lower()

    return "unknown"


# ---------------------------------------------------------
# FINAL VERDICT AGGREGATION
# ---------------------------------------------------------

def select_final_verdict(
    verification_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Aggregate NLI probabilities by source domain.

    Multiple passages from the same domain are averaged first.
    Each domain then receives equal weight.

    A supported or refuted verdict requires at least two
    distinct source domains under this prototype's policy.
    """

    empty_result = {
        "label": LABEL_NEI,
        "confidence": 0.0,
        "support_score": 0.0,
        "refute_score": 0.0,
        "nei_score": 0.0,
        "unique_domains": 0,
        "status": "no_usable_nli_results",
        "domain_probabilities": {},
    }

    if not verification_results:
        return empty_result

    domain_results: dict[str, list[dict[str, float]]] = {}

    for result in verification_results:

        probabilities = result.get("probabilities", {})

        if not isinstance(probabilities, dict):
            continue

        scores = {
            LABEL_SUPPORTED: get_probability(
                result, LABEL_SUPPORTED
            ),
            LABEL_REFUTED: get_probability(
                result, LABEL_REFUTED
            ),
            LABEL_NEI: get_probability(
                result, LABEL_NEI
            ),
        }

        total = sum(scores.values())

        if total <= 0:
            continue

        # Normalize probabilities safely.
        scores = {
            label: value / total
            for label, value in scores.items()
        }

        domain = get_source_domain(result)

        domain_results.setdefault(domain, []).append(scores)

    if not domain_results:
        return empty_result

    # Average passages belonging to the same domain.
    domain_averages: dict[str, dict[str, float]] = {}

    for domain, passages in domain_results.items():

        passage_count = len(passages)

        domain_averages[domain] = {
            label: sum(
                passage[label]
                for passage in passages
            ) / passage_count
            for label in (
                LABEL_SUPPORTED,
                LABEL_REFUTED,
                LABEL_NEI,
            )
        }

    # Give each domain equal weight.
    domain_count = len(domain_averages)

    aggregated = {
        label: sum(
            scores[label]
            for scores in domain_averages.values()
        ) / domain_count
        for label in (
            LABEL_SUPPORTED,
            LABEL_REFUTED,
            LABEL_NEI,
        )
    }

    support = aggregated[LABEL_SUPPORTED]
    refute = aggregated[LABEL_REFUTED]
    nei = aggregated[LABEL_NEI]

    # Conservative verdict selection.
    if domain_count < 2:

        label = LABEL_NEI
        status = "insufficient_independent_domains"

    elif max(support, refute) < 0.50:

        label = LABEL_NEI
        status = "weak_nli_signal"

    elif abs(support - refute) < 0.10:

        label = LABEL_NEI
        status = "conflicting_evidence"

    elif support > refute:

        label = LABEL_SUPPORTED
        status = "clear_support_signal"

    else:

        label = LABEL_REFUTED
        status = "clear_refutation_signal"

    return {
        "label": label,
        "confidence": float(aggregated[label]),
        "support_score": float(support),
        "refute_score": float(refute),
        "nei_score": float(nei),
        "unique_domains": domain_count,
        "status": status,
        "domain_probabilities": domain_averages,
    }


# ---------------------------------------------------------
# WEB CLAIM VERIFICATION
# ---------------------------------------------------------

def _verify_single_claim(
    claim: str,
    top_k: int = 5,
    search_limit: int = 5,
    max_documents: int = 8,
    retrieval_method: str = "hybrid",
) -> dict[str, Any]:
    """
    Verify a factual claim using live web evidence.

    Returns a structured report containing:
    - Final verdict
    - NLI confidence score
    - Evidence passages
    - Individual passage verification results
    - Source aggregation details
    """

    claim = claim.strip()

    # Handle empty input.
    if not claim:

        return {
            "claim": claim,
            "label": LABEL_NEI,
            "verdict": LABEL_NEI,
            "display_verdict": "NOT ENOUGH INFO",
            "confidence": 0.0,
            "evidence": [],
            "evidence_verification": [],
            "aggregation": {
                "status": "empty_claim",
                "unique_domains": 0,
            },
            "errors": [],
        }

    print("\nInvestigating claim:")
    print(claim)

    # -----------------------------------------------------
    # STEP 1: RETRIEVE WEB EVIDENCE
    # -----------------------------------------------------

    print("\nSearching the web and retrieving evidence...")

    try:

        evidence = retrieve_web_evidence(
            claim=claim,
            top_k=top_k,
            search_limit=search_limit,
            max_documents=max_documents,
            method=retrieval_method,
        )

    except Exception as error:

        return {
            "claim": claim,
            "label": LABEL_NEI,
            "verdict": LABEL_NEI,
            "display_verdict": "NOT ENOUGH INFO",
            "confidence": 0.0,
            "evidence": [],
            "evidence_verification": [],
            "aggregation": {
                "status": "evidence_retrieval_failed",
                "unique_domains": 0,
            },
            "errors": [str(error)],
        }

    if not evidence:

        return {
            "claim": claim,
            "label": LABEL_NEI,
            "verdict": LABEL_NEI,
            "display_verdict": "NOT ENOUGH INFO",
            "confidence": 0.0,
            "evidence": [],
            "evidence_verification": [],
            "aggregation": {
                "status": "no_evidence_found",
                "unique_domains": 0,
            },
            "errors": [],
        }

    print(f"\nEvidence passages retrieved: {len(evidence)}")

    # -----------------------------------------------------
    # STEP 2: INITIALIZE NLI VERIFIER
    # -----------------------------------------------------

    print("\nLoading the NLI verification model...")

    try:
        verifier = _get_shared_verifier()

    except Exception as error:

        return {
            "claim": claim,
            "label": LABEL_NEI,
            "verdict": LABEL_NEI,
            "display_verdict": "NOT ENOUGH INFO",
            "confidence": 0.0,
            "evidence": evidence,
            "evidence_verification": [],
            "aggregation": {
                "status": "verifier_initialization_failed",
                "unique_domains": 0,
            },
            "errors": [str(error)],
        }

    # -----------------------------------------------------
    # STEP 3: VERIFY EACH EVIDENCE PASSAGE
    # -----------------------------------------------------

    print("\nVerifying evidence against the claim...")

    verification_results: list[dict[str, Any]] = []
    evidence_verification: list[dict[str, Any]] = []
    verification_errors: list[str] = []

    for index, item in enumerate(evidence, start=1):

        evidence_text = (
            item.get("text")
            or item.get("evidence")
            or ""
        )

        if not evidence_text.strip():
            continue

        title = item.get("title", "Untitled source")
        url = item.get("url", "")
        source = item.get("source", "")

        print(f"\nVerifying passage {index}/{len(evidence)}")
        print(f"Source: {title}")

        try:

            result = verifier.verify_pair(
                claim,
                evidence_text,
            )

            probabilities = result.get("probabilities", {})

            verification_entry = {
                "title": title,
                "source": source,
                "url": url,
                "evidence": evidence_text,
                "probabilities": probabilities,
                "label": result.get("label", LABEL_NEI),
                "verdict": result.get("verdict", LABEL_NEI),
                "confidence": result.get("confidence", 0.0),
                "retrieval_score": item.get("score", 0.0),
            }

            evidence_verification.append(verification_entry)

            # The aggregator uses probabilities and source URL.
            verification_results.append(verification_entry)

            print(
                "NLI result:",
                display_verdict(
                    result.get("label", LABEL_NEI)
                ),
            )

        except Exception as error:

            message = (
                f"Passage {index} verification failed: {error}"
            )

            print(message)
            verification_errors.append(message)

    # -----------------------------------------------------
    # STEP 4: AGGREGATE RESULTS
    # -----------------------------------------------------

    print("\nAggregating verification results...")

    final = select_final_verdict(verification_results)

    final_label = final["label"]

    # -----------------------------------------------------
    # STEP 5: BUILD FINAL REPORT
    # -----------------------------------------------------

    report = {
        "claim": claim,

        "label": final_label,

        "verdict": final_label,

        "display_verdict": display_verdict(final_label),

        "confidence": final["confidence"],

        "evidence": evidence,

        "evidence_verification": evidence_verification,

        "aggregation": final,

        "retrieval_method": retrieval_method,

        "total_evidence": len(evidence),

        "verified_evidence": len(evidence_verification),

        "errors": verification_errors,
    }

    # -----------------------------------------------------
    # STEP 6: PRINT RESULTS
    # -----------------------------------------------------

    print("\n" + "=" * 55)
    print("CLAIMTRACE VERIFICATION RESULT")
    print("=" * 55)

    print(f"\nClaim: {claim}")

    print(
        "\nFinal verdict:",
        report["display_verdict"],
    )

    print(
        "NLI confidence score:",
        f"{report['confidence']:.4f}",
    )

    print(
        "Unique source domains:",
        final["unique_domains"],
    )

    print(
        "Aggregation status:",
        final["status"],
    )

    print(
        "\nSupport score:",
        f"{final['support_score']:.4f}",
    )

    print(
        "Refute score:",
        f"{final['refute_score']:.4f}",
    )

    print(
        "Not-enough-information score:",
        f"{final['nei_score']:.4f}",
    )

    print(
        "\nEvidence passages:",
        report["total_evidence"],
    )

    print(
        "Successfully verified passages:",
        report["verified_evidence"],
    )

    print("\nSources:")

    for index, item in enumerate(
        evidence_verification,
        start=1,
    ):

        print(f"\n{index}. {item['title']}")
        print("URL:", item["url"])
        print(
            "Verdict:",
            display_verdict(item["label"]),
        )

    if verification_errors:

        print("\nVerification warnings:")

        for error in verification_errors:
            print("-", error)

    print("\n" + "=" * 55)

    return report


# ---------------------------------------------------------
# CLAIM DECOMPOSITION + MULTI-SUBCLAIM VERIFICATION
# ---------------------------------------------------------

def verify_web_claim(
    claim: str,
    top_k: int = 5,
    search_limit: int = 5,
    max_documents: int = 8,
    retrieval_method: str = "hybrid",
) -> dict[str, Any]:
    """
    Decompose clearly compound claims and verify each subclaim separately.

    Compound-claim policy:
    - REFUTED if at least one subclaim is refuted.
    - SUPPORTED only if every subclaim is supported.
    - NOT ENOUGH INFO otherwise.

    This reflects conjunction semantics: every component must hold for
    the entire compound statement to be supported.
    """
    decomposition = decompose_claim(claim)
    subclaims = decomposition["subclaims"]

    if not subclaims:
        return _verify_single_claim(
            claim, top_k, search_limit, max_documents, retrieval_method
        )

    if len(subclaims) == 1:
        report = _verify_single_claim(
            subclaims[0]["text"],
            top_k=top_k,
            search_limit=search_limit,
            max_documents=max_documents,
            retrieval_method=retrieval_method,
        )
        report["decomposition"] = decomposition
        report["subclaim_results"] = [{
            **subclaims[0],
            "label": report.get("label", LABEL_NEI),
            "display_verdict": report.get("display_verdict", "NOT ENOUGH INFO"),
            "confidence": report.get("confidence", 0.0),
            "total_evidence": report.get("total_evidence", 0),
            "verified_evidence": report.get("verified_evidence", 0),
        }]
        report["claim"] = claim.strip()
        return report

    reports = []
    full_reports = []
    errors = []
    for item in subclaims:
        subreport = _verify_single_claim(
            item["text"],
            top_k=top_k,
            search_limit=search_limit,
            max_documents=max_documents,
            retrieval_method=retrieval_method,
        )
        full_reports.append(subreport)
        reports.append({
            **item,
            "label": subreport.get("label", LABEL_NEI),
            "display_verdict": subreport.get("display_verdict", "NOT ENOUGH INFO"),
            "confidence": subreport.get("confidence", 0.0),
            "total_evidence": subreport.get("total_evidence", 0),
            "verified_evidence": subreport.get("verified_evidence", 0),
            "aggregation_status": (subreport.get("aggregation") or {}).get("status", "unknown"),
        })
        errors.extend(subreport.get("errors", []) or [])

    labels = [item["label"] for item in reports]
    if LABEL_REFUTED in labels:
        overall = LABEL_REFUTED
        reason = "At least one component was predicted to be refuted."
    elif all(label == LABEL_SUPPORTED for label in labels):
        overall = LABEL_SUPPORTED
        reason = "Every decomposed component was predicted to be supported."
    else:
        overall = LABEL_NEI
        reason = "At least one component remains uncertain; the full compound claim is not established."

    # Keep subclaim evidence in its own report to avoid incorrectly
    # aggregating evidence for different propositions against one claim.
    combined_confidence = (
        sum(float(item["confidence"] or 0.0) for item in reports) / len(reports)
    )
    compound_domains = set()
    for subreport in full_reports:
        for evidence_item in subreport.get("evidence_verification", []) or []:
            domain = urlparse(str(evidence_item.get("url") or "")).netloc.lower()
            if domain.startswith("www."):
                domain = domain[4:]
            if domain:
                compound_domains.add(domain)

    return {
        "claim": claim.strip(),
        "label": overall,
        "verdict": overall,
        "display_verdict": display_verdict(overall),
        "confidence": combined_confidence,
        "evidence": [],
        "evidence_verification": [],
        "aggregation": {
            "status": "compound_claim_conservative_policy",
            "reason": reason,
            "subclaim_count": len(reports),
            "unique_domains": len(compound_domains),
            "support_score": 0.0,
            "refute_score": 0.0,
            "nei_score": 0.0,
        },
        "total_evidence": sum(item["total_evidence"] for item in reports),
        "verified_evidence": sum(item["verified_evidence"] for item in reports),
        "errors": errors,
        "retrieval_method": retrieval_method,
        "decomposition": decomposition,
        "subclaim_results": reports,
        "subclaim_reports": [
            {"id": item["id"], "claim": item["text"], "report": report}
            for item, report in zip(subclaims, full_reports)
        ],
    }


# ---------------------------------------------------------
# MAIN TEST
# ---------------------------------------------------------

if __name__ == "__main__":

    test_claim = (
        "Narendra Modi is chief minister of Karnataka"
    )

    result = verify_web_claim(
        claim=test_claim,
        top_k=5,
        search_limit=5,
        max_documents=8,
        retrieval_method="hybrid",
    )
