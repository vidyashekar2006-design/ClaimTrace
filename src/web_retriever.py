"""
ClaimTrace Open-Web Evidence Retriever
--------------------------------------
Retrieves factual evidence from Wikipedia.

This is the first layer of ClaimTrace's open-domain architecture.
It does NOT replace the existing local corpus yet.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

import requests
from bs4 import BeautifulSoup


WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"

HEADERS = {
    "User-Agent": "ClaimTrace/1.0 (educational fact verification project)"
}


def search_wikipedia(query: str, limit: int = 5) -> list[dict[str, Any]]:
    """
    Search Wikipedia and return basic page information.
    """

    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "format": "json",
        "srlimit": limit,
    }

    response = requests.get(
        WIKIPEDIA_API,
        params=params,
        headers=HEADERS,
        timeout=10,
    )
    response.raise_for_status()

    data = response.json()

    results = data.get("query", {}).get("search", [])

    return [
        {
            "title": item.get("title", ""),
            "url": (
                "https://en.wikipedia.org/wiki/"
                + quote(item.get("title", "").replace(" ", "_"))
            ),
        }
        for item in results
    ]


def fetch_wikipedia_page(title: str) -> dict[str, Any] | None:
    """
    Fetch and extract readable text from a Wikipedia page.
    """

    params = {
        "action": "parse",
        "page": title,
        "prop": "text",
        "format": "json",
        "formatversion": 2,
    }

    response = requests.get(
        WIKIPEDIA_API,
        params=params,
        headers=HEADERS,
        timeout=10,
    )
    response.raise_for_status()

    data = response.json()

    if "parse" not in data:
        return None

    html = data["parse"].get("text", "")

    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "table", "sup"]):
        tag.decompose()

    paragraphs = [
        p.get_text(" ", strip=True)
        for p in soup.find_all("p")
    ]

    text = "\n".join(
        paragraph
        for paragraph in paragraphs
        if len(paragraph) > 40
    )

    if not text.strip():
        return None

    return {
        "title": title,
        "url": (
            "https://en.wikipedia.org/wiki/"
            + quote(title.replace(" ", "_"))
        ),
        "source": "Wikipedia",
        "source_type": "encyclopedia",
        "quality_score": 0.70,
        "text": text,
    }


def retrieve_wikipedia_evidence(
    claim: str,
    search_limit: int = 3,
) -> list[dict[str, Any]]:
    """
    Main public function.

    Claim -> Wikipedia search -> fetch pages -> return evidence documents.
    """

    search_results = search_wikipedia(
        query=claim,
        limit=search_limit,
    )

    documents: list[dict[str, Any]] = []

    for result in search_results:
        title = result["title"]

        try:
            document = fetch_wikipedia_page(title)

            if document:
                documents.append(document)

        except requests.RequestException:
            # Skip a failed page instead of crashing the whole verification.
            continue

    return documents