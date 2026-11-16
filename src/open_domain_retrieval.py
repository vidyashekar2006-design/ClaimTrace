"""
ClaimTrace Open-Domain Retrieval Pipeline
"""

from typing import Any

from src.document_processor import process_documents
from src.retrieval import DocumentSentence, HybridRetriever
from src.web_retriever import retrieve_wikipedia_evidence


def passages_to_document_sentences(
    passages: list[dict[str, Any]],
) -> tuple[list[DocumentSentence], dict[str, dict[str, Any]]]:

    sentences = []
    metadata = {}

    for index, passage in enumerate(passages):

        doc_id = (
            passage.get("title", "Web Document")
            .replace(" ", "_")
        )

        sentence = DocumentSentence(
            doc_id=doc_id,
            line_num=index,
            text=passage.get("text", ""),
        )

        sentences.append(sentence)

        metadata[sentence.identifier] = {
            "title": passage.get("title", "Unknown"),
            "url": passage.get("url", ""),
            "source": passage.get("source", "Unknown"),
            "source_type": passage.get(
                "source_type",
                "general_web",
            ),
            "quality_score": passage.get(
                "quality_score",
                0.5,
            ),
        }

    return sentences, metadata


def retrieve_open_domain_evidence(
    claim: str,
    top_k: int = 5,
    method: str = "hybrid",
) -> list[dict[str, Any]]:

    documents = retrieve_wikipedia_evidence(
        claim,
        search_limit=3,
    )

    if not documents:
        return []

    passages = process_documents(documents)

    if not passages:
        return []

    sentences, metadata = passages_to_document_sentences(
        passages
    )

    if not sentences:
        return []

    retriever = HybridRetriever(sentences)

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

    enriched_results = []

    for result in results:

        identifier = result.get("identifier", "")

        enriched_results.append(
            {
                **result,
                **metadata.get(identifier, {}),
            }
        )

    return enriched_results