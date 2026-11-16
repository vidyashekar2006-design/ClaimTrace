"""
ClaimTrace Web Document Retriever
----------------------------------
Fetches webpage content and uses Tavily's returned content as a
fallback when a website blocks direct extraction.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup


HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}


def get_domain(url: str) -> str:
    """Extract the domain from a URL."""

    try:
        return urlparse(url).netloc.replace("www.", "")
    except Exception:
        return ""


def extract_webpage_text(url: str, timeout: int = 15) -> str:
    """Extract readable text from a webpage."""

    try:
        response = requests.get(
            url,
            headers=HEADERS,
            timeout=timeout,
        )
        response.raise_for_status()

        content_type = response.headers.get("Content-Type", "").lower()

        if "text/html" not in content_type:
            return ""

        soup = BeautifulSoup(response.text, "html.parser")

        for element in soup(
            [
                "script",
                "style",
                "nav",
                "footer",
                "header",
                "aside",
                "form",
                "noscript",
                "svg",
                "button",
                "iframe",
                "table",
                "figure",
            ]
        ):
            element.decompose()

        content = (
            soup.find("article")
            or soup.find("main")
            or soup.find("div", {"id": "mw-content-text"})
            or soup.body
        )

        if not content:
            return ""

        paragraphs = []

        for paragraph in content.find_all("p"):
            text = paragraph.get_text(" ", strip=True)

            if len(text) > 80:
                paragraphs.append(text)

        # Remove duplicate paragraphs while preserving order.
        unique_paragraphs = list(dict.fromkeys(paragraphs))

        return "\n".join(unique_paragraphs).strip()

    except requests.RequestException:
        return ""

    except Exception:
        return ""


def fetch_search_result(result: dict[str, Any]) -> dict[str, Any] | None:
    """
    Fetch one search result.

    Direct webpage extraction is preferred.
    Tavily content/snippet is used only when extraction fails.
    """

    url = result.get("url", "").strip()

    if not url:
        return None

    title = result.get("title", "Unknown")
    domain = result.get("domain") or get_domain(url)

    # First attempt: extract the actual webpage.
    webpage_text = extract_webpage_text(url)

    if webpage_text:
        return {
            "title": title,
            "url": url,
            "source": domain or "Unknown",
            "source_type": "web",
            "quality_score": 0.50,
            "search_score": result.get("score", 0.0),
            "content_source": "webpage_extraction",
            "text": webpage_text,
        }

    # Fallback: use content returned by Tavily.
    fallback_text = (
        result.get("content")
        or result.get("snippet")
        or ""
    ).strip()

    if len(fallback_text) < 40:
        return None

    return {
        "title": title,
        "url": url,
        "source": domain or "Unknown",
        "source_type": "web_search_fallback",
        "quality_score": 0.50,
        "search_score": result.get("score", 0.0),
        "content_source": "tavily_search_content",
        "text": fallback_text,
    }


def retrieve_web_documents(
    search_results: list[dict[str, Any]],
    max_documents: int = 5,
) -> list[dict[str, Any]]:
    """Retrieve documents from search results."""

    documents = []

    for result in search_results:

        if len(documents) >= max_documents:
            break

        try:
            document = fetch_search_result(result)

            if document:
                documents.append(document)

        except Exception as error:
            print(
                f"Warning: Could not retrieve "
                f"{result.get('url', 'unknown URL')}: {error}"
            )

    return documents


if __name__ == "__main__":

    from src.web_search import search_claim_sources

    test_claim = "Narendra Modi is chief minister of Karnataka"

    print("\nSearching for sources...\n")

    search_results = search_claim_sources(
        test_claim,
        limit=5,
    )

    print(f"Search results: {len(search_results)}")

    documents = retrieve_web_documents(
        search_results,
        max_documents=5,
    )

    print(f"\nDocuments retrieved: {len(documents)}")

    for index, document in enumerate(documents, start=1):

        print(f"\n{'=' * 65}")
        print(f"Document {index}: {document['title']}")
        print(f"Source: {document['source']}")
        print(f"Content method: {document['content_source']}")
        print(f"Text length: {len(document['text'])}")
        print(f"URL: {document['url']}")
        print(f"\nPreview:\n{document['text'][:500]}")