"""
ClaimTrace Multi-Query Web Evidence Pipeline
---------------------------------------------

Uses claim-aware query generation to search the web from
multiple investigation angles before retrieving and ranking
evidence.

Pipeline:

Claim
  ↓
Generate investigation queries
  ↓
Multi-query web search
  ↓
Remove duplicate sources
  ↓
Fetch webpages
  ↓
Document processing
  ↓
BM25 / Semantic / Hybrid ranking
  ↓
Top evidence passages
"""

from __future__ import annotations

from typing import Any

from src.document_processor import process_documents
from src.query_generator import generate_investigation_queries
from src.retrieval import DocumentSentence, HybridRetriever
from src.web_document_retriever import retrieve_web_documents
from src.web_search import search_claim_sources


# ============================================================
# PASSAGES → DOCUMENT SENTENCES
# ============================================================

def passages_to_document_sentences(
    passages: list[dict[str, Any]],
) -> tuple[
    list[DocumentSentence],
    dict[str, dict[str, Any]],
]:
    """
    Convert processed passages into ClaimTrace DocumentSentence
    objects while preserving source metadata.
    """

    sentences: list[DocumentSentence] = []

    metadata: dict[str, dict[str, Any]] = {}

    for index, passage in enumerate(passages):

        text = str(
            passage.get("text", "")
        ).strip()

        if not text:
            continue

        base_title = str(
            passage.get("title", "Web_Document")
        )

        base_title = (
            base_title
            .replace(" ", "_")
            .replace("/", "_")
            .replace("\\", "_")
        )

        doc_id = f"{base_title}_{index}"

        sentence = DocumentSentence(
            doc_id=doc_id,
            line_num=index,
            text=text,
        )

        sentences.append(sentence)

        metadata[sentence.identifier] = {
            "title": passage.get(
                "title",
                "Unknown",
            ),
            "url": passage.get(
                "url",
                "",
            ),
            "source": passage.get(
                "source",
                "Unknown",
            ),
            "source_type": passage.get(
                "source_type",
                "web",
            ),
            "quality_score": passage.get(
                "quality_score",
                0.50,
            ),
        }

    return sentences, metadata


# ============================================================
# MULTI-QUERY SEARCH
# ============================================================

def search_multiple_queries(
    queries: list[str],
    results_per_query: int = 5,
) -> list[dict[str, Any]]:
    """
    Search the web using multiple investigation queries.

    Duplicate URLs are removed.
    """

    all_results: list[dict[str, Any]] = []

    seen_urls: set[str] = set()

    for query in queries:

        try:

            results = search_claim_sources(
                query,
                limit=results_per_query,
            )

        except Exception:

            continue

        for result in results:

            url = str(
                result.get("url", "")
            ).strip()

            if not url:
                continue

            normalized_url = (
                url.rstrip("/")
                .lower()
            )

            if normalized_url in seen_urls:
                continue

            seen_urls.add(
                normalized_url
            )

            all_results.append(
                result
            )

    return all_results


# ============================================================
# MAIN WEB EVIDENCE RETRIEVAL
# ============================================================

def retrieve_web_evidence(
    claim: str,
    top_k: int = 5,
    search_limit: int = 5,
    max_documents: int = 8,
    method: str = "hybrid",
) -> list[dict[str, Any]]:
    """
    Retrieve evidence from the open web using multiple
    claim-aware investigation queries.
    """

    claim = str(claim).strip()

    if not claim:
        return []

    # --------------------------------------------------------
    # STEP 1: GENERATE INVESTIGATION QUERIES
    # --------------------------------------------------------

    queries = (
        generate_investigation_queries(
            claim,
            max_queries=5,
        )
    )

    if not queries:
        return []

    # --------------------------------------------------------
    # STEP 2: MULTI-QUERY WEB SEARCH
    # --------------------------------------------------------

    search_results = (
        search_multiple_queries(
            queries=queries,
            results_per_query=search_limit,
        )
    )

    if not search_results:
        return []

    # --------------------------------------------------------
    # STEP 3: FETCH WEB DOCUMENTS
    # --------------------------------------------------------

    documents = retrieve_web_documents(
        search_results,
        max_documents=max_documents,
    )

    if not documents:
        return []

    # --------------------------------------------------------
    # STEP 4: PROCESS DOCUMENTS
    # --------------------------------------------------------

    passages = process_documents(
        documents
    )

    if not passages:
        return []

    # --------------------------------------------------------
    # STEP 5: CREATE RETRIEVER OBJECTS
    # --------------------------------------------------------

    sentences, metadata = (
        passages_to_document_sentences(
            passages
        )
    )

    if not sentences:
        return []

    # --------------------------------------------------------
    # STEP 6: INITIALIZE RETRIEVER
    # --------------------------------------------------------

    retriever = HybridRetriever(
        sentences
    )

    # --------------------------------------------------------
    # STEP 7: RETRIEVE TOP EVIDENCE
    # --------------------------------------------------------

    method = method.lower().strip()

    if method == "bm25":

        results = retriever.retrieve_bm25(
            claim,
            top_k=top_k,
        )

    elif method == "semantic":

        results = retriever.retrieve_semantic(
            claim,
            top_k=top_k,
        )

    else:

        results = retriever.retrieve_hybrid(
            claim,
            top_k=top_k,
        )

    # --------------------------------------------------------
    # STEP 8: ATTACH SOURCE METADATA
    # --------------------------------------------------------

    enriched_results: list[dict[str, Any]] = []

    for result in results:

        identifier = result.get(
            "identifier",
            "",
        )

        enriched_results.append(
            {
                **result,
                **metadata.get(
                    identifier,
                    {},
                ),
            }
        )

    return enriched_results


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    test_claim = (
        "Narendra Modi is chief minister of Karnataka"
    )

    print("\nInvestigating claim:\n")

    print(test_claim)

    print(
        "\nGenerating investigation queries..."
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
        print(f"{index}. {query}")

    print(
        "\nSearching the real web and retrieving evidence...\n"
    )

    evidence = retrieve_web_evidence(
        claim=test_claim,
        top_k=5,
        search_limit=5,
        max_documents=8,
        method="hybrid",
    )

    print(
        f"Evidence passages found: {len(evidence)}\n"
    )

    for index, item in enumerate(
        evidence,
        start=1,
    ):

        print("=" * 70)

        print(
            f"{index}. "
            f"{item.get('title', 'Unknown')}"
        )

        print(
            f"Source: "
            f"{item.get('source', 'Unknown')}"
        )

        print(
            f"URL: "
            f"{item.get('url', '')}"
        )

        print(
            f"Score: "
            f"{item.get('score', 0):.4f}"
        )

        print("\nEvidence:\n")

        print(
            item.get("text", "")
        )

        print()