"""
ClaimTrace Verification Module

Provides:
1. BaselineLogisticVerifier
2. TransformerNLIVerifier

Supported labels:
    SUPPORTED
    REFUTED
    NEI
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Union


# ============================================================
# LABEL CONSTANTS
# ============================================================

LABEL_SUPPORTED = "SUPPORTED"
LABEL_REFUTED = "REFUTED"
LABEL_NEI = "NEI"

ALL_LABELS = [
    LABEL_SUPPORTED,
    LABEL_REFUTED,
    LABEL_NEI,
]


# ============================================================
# TEXT HELPERS
# ============================================================

def _normalize(text: str) -> str:
    """Normalize text for lexical comparison."""

    text = str(text).lower()

    text = re.sub(
        r"[^a-z0-9\s']",
        " ",
        text,
    )

    text = re.sub(
        r"\s+",
        " ",
        text,
    ).strip()

    return text


def _tokens(text: str) -> set[str]:
    """Return normalized tokens."""

    return set(
        _normalize(text).split()
    )


def _content_tokens(text: str) -> set[str]:
    """Return meaningful content words."""

    stop_words = {
        "a", "an", "the",
        "is", "are", "was", "were",
        "be", "been", "being",
        "has", "have", "had",
        "do", "does", "did",
        "and", "or", "but",
        "if", "then", "than",
        "of", "to", "in", "on",
        "at", "for", "from",
        "with", "by", "as",
        "into", "about",
        "that", "this",
        "these", "those",
        "he", "she", "it",
        "they", "them",
        "his", "her", "their",
        "also", "which",
    }

    return {
        token
        for token in _tokens(text)
        if token not in stop_words
        and len(token) > 1
    }


def _content_overlap(
    claim: str,
    evidence: str,
) -> float:
    """Calculate claim-content overlap with evidence."""

    claim_tokens = _content_tokens(claim)
    evidence_tokens = _content_tokens(evidence)

    if not claim_tokens:
        return 0.0

    return (
        len(claim_tokens & evidence_tokens)
        / len(claim_tokens)
    )


def _shared_content_count(
    claim: str,
    evidence: str,
) -> int:
    """Count shared meaningful words."""

    return len(
        _content_tokens(claim)
        & _content_tokens(evidence)
    )


def _has_negation(text: str) -> bool:
    """Detect common English negation."""

    normalized = _normalize(text)

    patterns = [
        r"\bnot\b",
        r"\bno\b",
        r"\bnever\b",
        r"\bneither\b",
        r"\bnor\b",
        r"\bwithout\b",
        r"\bnone\b",
        r"\bnothing\b",
        r"\bnobody\b",
        r"\bnowhere\b",
        r"\bcannot\b",
        r"\bcan't\b",
        r"\bwon't\b",
        r"\bdon't\b",
        r"\bdoesn't\b",
        r"\bdidn't\b",
        r"\bisn't\b",
        r"\baren't\b",
        r"\bwasn't\b",
        r"\bweren't\b",
        r"\bhasn't\b",
        r"\bhaven't\b",
        r"\bhadn't\b",
    ]

    return any(
        re.search(pattern, normalized)
        for pattern in patterns
    )


# ============================================================
# RESULT HELPER
# ============================================================

def _make_result(
    label: str,
    confidence: float,
) -> Dict[str, object]:
    """Create a standard verification result."""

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
        for item in ALL_LABELS
        if item != label
    ]

    if remaining > 0 and len(other_labels) == 2:
        probabilities[other_labels[0]] = remaining / 2
        probabilities[other_labels[1]] = remaining / 2

    return {
        "label": label,
        "verdict": label,
        "confidence": confidence,
        "probabilities": probabilities,
        "scores": probabilities,
    }


# ============================================================
# BASELINE LOGISTIC VERIFIER
# ============================================================

class BaselineLogisticVerifier:
    """
    Baseline verifier.

    Modes:
    1. TF-IDF + Logistic Regression when fitted.
    2. Lightweight lexical rules when not fitted.
    """

    def __init__(self) -> None:
        self.is_fitted = False
        self.model = None
        self.vectorizer = None

    def fit(
        self,
        texts: List[str],
        labels: List[str],
    ) -> "BaselineLogisticVerifier":
        """Train TF-IDF + Logistic Regression."""

        from sklearn.feature_extraction.text import (
            TfidfVectorizer,
        )
        from sklearn.linear_model import (
            LogisticRegression,
        )

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=1,
        )

        X = self.vectorizer.fit_transform(texts)

        self.model = LogisticRegression(
            max_iter=1000,
            random_state=42,
        )

        self.model.fit(X, labels)

        self.is_fitted = True

        return self

    def _rule_based_predict(
        self,
        claim: str,
        evidence: Union[List[str], str],
    ) -> Dict[str, object]:
        """Lightweight fallback verification."""

        if isinstance(evidence, str):
            evidence_text = evidence
        else:
            evidence_text = " ".join(
                str(item)
                for item in evidence
                if str(item).strip()
            )

        if not evidence_text.strip():
            return _make_result(
                LABEL_NEI,
                1.0,
            )

        claim_negated = _has_negation(claim)
        evidence_negated = _has_negation(
            evidence_text
        )

        overlap = _content_overlap(
            claim,
            evidence_text,
        )

        shared = _shared_content_count(
            claim,
            evidence_text,
        )

        if (
            claim_negated
            and not evidence_negated
            and shared >= 2
        ):
            return _make_result(
                LABEL_REFUTED,
                0.95,
            )

        if (
            not claim_negated
            and not evidence_negated
            and overlap >= 0.50
            and shared >= 3
        ):
            return _make_result(
                LABEL_SUPPORTED,
                0.92,
            )

        if (
            claim_negated
            and evidence_negated
            and overlap >= 0.50
            and shared >= 3
        ):
            return _make_result(
                LABEL_SUPPORTED,
                0.90,
            )

        return _make_result(
            LABEL_NEI,
            0.85,
        )

    def predict(
        self,
        claim: str,
        evidence: Optional[
            Union[List[str], str]
        ] = None,
    ) -> Dict[str, object]:
        """Predict verification label."""

        if evidence is not None:

            rule_result = self._rule_based_predict(
                claim,
                evidence,
            )

            if not self.is_fitted:
                return rule_result

            if rule_result["label"] in {
                LABEL_SUPPORTED,
                LABEL_REFUTED,
            }:
                return rule_result

            if isinstance(evidence, str):
                evidence_text = evidence
            else:
                evidence_text = " ".join(
                    str(item)
                    for item in evidence
                    if str(item).strip()
                )

            text = f"{claim} {evidence_text}"

        else:

            if not self.is_fitted:
                return _make_result(
                    LABEL_NEI,
                    1.0,
                )

            text = claim

        X = self.vectorizer.transform([text])

        prediction = self.model.predict(X)[0]

        probabilities_array = (
            self.model.predict_proba(X)[0]
        )

        probabilities = {
            label: 0.0
            for label in ALL_LABELS
        }

        for class_label, probability in zip(
            self.model.classes_,
            probabilities_array,
        ):
            if class_label in probabilities:
                probabilities[class_label] = float(
                    probability
                )

        confidence = float(
            max(probabilities.values())
        )

        return {
            "label": prediction,
            "verdict": prediction,
            "confidence": confidence,
            "probabilities": probabilities,
            "scores": probabilities,
        }


# ============================================================
# TRANSFORMER NLI VERIFIER
# ============================================================

class TransformerNLIVerifier:
    """
    Transformer-based Natural Language Inference verifier.

    Entailment     -> SUPPORTED
    Contradiction  -> REFUTED
    Neutral        -> NEI
    """

    def __init__(
        self,
        model_name: str = (
            "typeform/distilbert-base-uncased-mnli"
        ),
        device: Optional[int] = None,
    ) -> None:

        self.model_name = model_name

        try:
            from transformers import pipeline
        except ImportError as exc:
            raise ImportError(
                "transformers is required for "
                "TransformerNLIVerifier."
            ) from exc

        pipeline_kwargs = {
            "task": "text-classification",
            "model": model_name,
        }

        if device is not None:
            pipeline_kwargs["device"] = device

        self.pipeline = pipeline(
            **pipeline_kwargs
        )

    # --------------------------------------------------------
    # LABEL MAPPING
    # --------------------------------------------------------

    @staticmethod
    def _map_label(label: str) -> str:
        """Map model labels to ClaimTrace verdict labels."""

        normalized = str(label).strip().upper()

        mapping = {
            "LABEL_0": LABEL_SUPPORTED,
            "LABEL_1": LABEL_NEI,
            "LABEL_2": LABEL_REFUTED,

            "ENTAILMENT": LABEL_SUPPORTED,
            "CONTRADICTION": LABEL_REFUTED,
            "NEUTRAL": LABEL_NEI,

            "SUPPORTED": LABEL_SUPPORTED,
            "REFUTED": LABEL_REFUTED,
            "NEI": LABEL_NEI,
        }

        return mapping.get(normalized, LABEL_NEI)



    # --------------------------------------------------------
    # SINGLE NLI PREDICTION
    # --------------------------------------------------------

    def _predict_single(
        self,
        claim: str,
        evidence: str,
    ) -> Dict[str, float]:
        """
        Run NLI on one evidence-claim pair.

        Premise: evidence
        Hypothesis: claim
        """

        results = self.pipeline(
            {
                "text": evidence,
                "text_pair": claim,
            },
            top_k=None,
            truncation=True,
        )

        scores = {
            LABEL_SUPPORTED: 0.0,
            LABEL_REFUTED: 0.0,
            LABEL_NEI: 0.0,
        }

        # Some pipeline versions may return
        # nested lists.
        if (
            isinstance(results, list)
            and results
            and isinstance(results[0], list)
        ):
            results = results[0]

        if not isinstance(results, list):
            results = [results]

        for result in results:

            if not isinstance(result, dict):
                continue

            label = self._map_label(
                result.get("label", "")
            )

            score = float(
                result.get("score", 0.0)
            )

            scores[label] = max(
                scores[label],
                score,
            )

        total = sum(scores.values())

        if total <= 0:
            return {
                LABEL_SUPPORTED: 0.0,
                LABEL_REFUTED: 0.0,
                LABEL_NEI: 1.0,
            }

        return {
            label: score / total
            for label, score in scores.items()
        }

    # --------------------------------------------------------
    # CALIBRATION
    # --------------------------------------------------------

    def _calibrate(
        self,
        claim: str,
        evidence: str,
        scores: Dict[str, float],
    ) -> Dict[str, float]:
        """
        Minimal calibration.

        The Transformer remains the primary decision-maker.
        """

        total = sum(
            float(scores.get(label, 0.0))
            for label in ALL_LABELS
        )

        if total <= 0:
            return {
                LABEL_SUPPORTED: 0.0,
                LABEL_REFUTED: 0.0,
                LABEL_NEI: 1.0,
            }

        return {
            label: float(
                scores.get(label, 0.0)
            ) / total
            for label in ALL_LABELS
        }

    # --------------------------------------------------------
    # VERIFY ONE PAIR
    # --------------------------------------------------------

    def verify_pair(
        self,
        claim: str,
        evidence: str,
    ) -> Dict[str, object]:
        """Verify one claim-evidence pair."""

        if not str(claim).strip():
            return _make_result(
                LABEL_NEI,
                1.0,
            )

        if not str(evidence).strip():
            return _make_result(
                LABEL_NEI,
                1.0,
            )

        raw_scores = self._predict_single(
            claim,
            evidence,
        )

        probabilities = self._calibrate(
            claim,
            evidence,
            raw_scores,
        )

        label = max(
            probabilities,
            key=probabilities.get,
        )

        return {
            "label": label,
            "verdict": label,
            "confidence": float(
                probabilities[label]
            ),
            "probabilities": probabilities,
            "scores": probabilities,
        }

    # --------------------------------------------------------
    # VERIFY MULTIPLE EVIDENCE PASSAGES
    # --------------------------------------------------------

    def verify(
        self,
        claim: str,
        evidence: Union[List[str], str],
    ) -> Dict[str, object]:
        """
        Verify a claim using relevance-aware evidence aggregation.

        All passages remain available for explainability, but only
        sufficiently relevant passages influence the final verdict.
        """

        if isinstance(evidence, str):
            evidence_list = [evidence]
        else:
            evidence_list = list(evidence)

        evidence_list = [
            str(item).strip()
            for item in evidence_list
            if str(item).strip()
        ]

        if not str(claim).strip() or not evidence_list:
            result = _make_result(LABEL_NEI, 1.0)
            result["evidence_results"] = []
            return result

        relevance_threshold = 0.50
        evidence_results = []

        for evidence_text in evidence_list:
            result = self.verify_pair(claim, evidence_text)
            relevance = _content_overlap(claim, evidence_text)

            evidence_results.append({
                "evidence": evidence_text,
                "relevance": float(relevance),
                **result,
            })

        relevant_results = [
            item
            for item in evidence_results
            if item["relevance"] >= relevance_threshold
        ]

        if not relevant_results:
            result = _make_result(LABEL_NEI, 1.0)
            result["evidence_results"] = evidence_results
            return result

        aggregated_scores = {
            LABEL_SUPPORTED: 0.0,
            LABEL_REFUTED: 0.0,
            LABEL_NEI: 0.0,
        }

        total_weight = 0.0

        for item in relevant_results:
            weight = float(item["relevance"])
            probabilities = item["probabilities"]

            for label in ALL_LABELS:
                aggregated_scores[label] += (
                    float(probabilities.get(label, 0.0)) * weight
                )

            total_weight += weight

        if total_weight <= 0:
            result = _make_result(LABEL_NEI, 1.0)
            result["evidence_results"] = evidence_results
            return result

        aggregated_scores = {
            label: score / total_weight
            for label, score in aggregated_scores.items()
        }

        final_label = max(
            aggregated_scores,
            key=aggregated_scores.get,
        )

        return {
            "label": final_label,
            "verdict": final_label,
            "confidence": float(aggregated_scores[final_label]),
            "probabilities": aggregated_scores,
            "scores": aggregated_scores,
            "evidence_results": evidence_results,
        }

    def predict(
        self,
        claim: str,
        evidence: Union[List[str], str],
    ) -> Dict[str, object]:
        """Compatibility alias."""

        return self.verify(
            claim,
            evidence,
        )


# ============================================================
# FACTORY
# ============================================================

def create_verifier(
    model_name: str = (
        "typeform/distilbert-base-uncased-mnli"
    ),
) -> TransformerNLIVerifier:
    """Create the default NLI verifier."""

    return TransformerNLIVerifier(
        model_name=model_name
    )


# ============================================================
# EXPORTS
# ============================================================

__all__ = [
    "LABEL_SUPPORTED",
    "LABEL_REFUTED",
    "LABEL_NEI",
    "ALL_LABELS",
    "BaselineLogisticVerifier",
    "TransformerNLIVerifier",
    "create_verifier",
]
