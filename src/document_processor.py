"""
ClaimTrace Document Processor
-----------------------------
Converts retrieved web documents into smaller evidence passages.

Each passage keeps its source metadata so that ClaimTrace can
show where the evidence came from.
"""

from __future__ import annotations

import re
from typing import Any


def clean_text(text: str) -> str:
    """
    Clean unnecessary whitespace and normalize text.
    """

    if not text:
        return ""

    text = re.sub(r"\s+", " ", text)

    return text.strip()


def split_into_passages(
    text: str,
    chunk_size: int = 700,
    overlap: int = 120,
) -> list[str]:
    """
    Split text into overlapping passages.

    Overlap helps prevent important information from being
    lost at the boundary between two passages.
    """

    text = clean_text(text)

    if not text:
        return []

    if len(text) <= chunk_size:
        return [text]

    passages: list[str] = []

    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)

        # Try to avoid cutting in the middle of a sentence.
        if end < text_length:
            sentence_end = max(
                text.rfind(". ", start, end),
                text.rfind("! ", start, end),
                text.rfind("? ", start, end),
            )

            if sentence_end > start + chunk_size // 2:
                end = sentence_end + 1

        passage = text[start:end].strip()

        if len(passage) > 40:
            passages.append(passage)

        if end >= text_length:
            break

        start = max(end - overlap, start + 1)

    return passages


def document_to_passages(
    document: dict[str, Any],
    chunk_size: int = 700,
    overlap: int = 120,
) -> list[dict[str, Any]]:
    """
    Convert one web document into evidence passages while
    preserving source metadata.
    """

    text = document.get("text", "")

    chunks = split_into_passages(
        text,
        chunk_size=chunk_size,
        overlap=overlap,
    )

    passages: list[dict[str, Any]] = []

    for index, chunk in enumerate(chunks):

        passages.append(
            {
                "id": f"{document.get('title', 'document')}_{index}",
                "text": chunk,
                "title": document.get("title", "Unknown"),
                "url": document.get("url", ""),
                "source": document.get("source", "Unknown"),
                "source_type": document.get(
                    "source_type",
                    "general_web",
                ),
                "quality_score": float(
                    document.get("quality_score", 0.5)
                ),
            }
        )

    return passages


def process_documents(
    documents: list[dict[str, Any]],
    chunk_size: int = 700,
    overlap: int = 120,
) -> list[dict[str, Any]]:
    """
    Convert multiple documents into one dynamic evidence corpus.
    """

    all_passages: list[dict[str, Any]] = []

    for document in documents:

        passages = document_to_passages(
            document,
            chunk_size=chunk_size,
            overlap=overlap,
        )

        all_passages.extend(passages)

    return all_passages