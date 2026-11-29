
"""
ClaimTrace Web Search
---------------------
Live web search powered by Tavily.

This module discovers relevant webpages.
Evidence extraction and claim verification
are handled by separate ClaimTrace modules.
"""

from __future__ import annotations

import os
from typing import Any
from urllib.parse import urlparse

import requests


TAVILY_SEARCH_URL = "https://api.tavily.com/search"


def _get_domain(url: str) -> str:
    """Return a clean domain name from a URL."""
    try:
        domain = urlparse(url).netloc.lower()

        if domain.startswith("www."):
            domain = domain[4:]

        return domain
    except Exception:
        return ""


def search_web(
    query: str,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """
    Search the live web using Tavily.

    Returns results containing:
    title, url, snippet, domain, score, content.
    """

    query = str(query).strip()

    if not query:
        return []

    api_key = os.getenv("TAVILY_API_KEY", "").strip()

    if not api_key:
        raise RuntimeError(
            "TAVILY_API_KEY is missing. "
            "Set it in your PowerShell environment."
        )

    payload = {
        "query": query,
        "search_depth": "basic",
        "max_results": max(1, min(int(limit), 20)),
        "include_answer": False,
        "include_raw_content": False,
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    try:
        response = requests.post(
            TAVILY_SEARCH_URL,
            headers=headers,
            json=payload,
            timeout=30,
        )

        response.raise_for_status()

        data = response.json()

    except requests.RequestException as exc:
        raise RuntimeError(
            f"Tavily search request failed: {exc}"
        ) from exc

    results: list[dict[str, Any]] = []
    seen_urls: set[str] = set()

    for item in data.get("results", []):

        url = str(item.get("url", "")).strip()

        if not url or url in seen_urls:
            continue

        title = str(item.get("title", "")).strip()
        content = str(item.get("content", "")).strip()

        results.append({
            "title": title,
            "url": url,
            "snippet": content,
            "domain": _get_domain(url),
            "score": item.get("score", 0.0),
            "content": content,
        })

        seen_urls.add(url)

        if len(results) >= limit:
            break

    return results


def search_claim_sources(
    claim: str,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """
    Main ClaimTrace search function.

    Searches the live web for sources relevant
    to a user's factual claim.
    """

    return search_web(
        query=claim,
        limit=limit,
    )


if __name__ == "__main__":

    test_claim = (
        "Narendra Modi is chief minister of Karnataka"
    )

    print(f"\nSearching live web for:\n{test_claim}\n")

    try:
        results = search_claim_sources(
            test_claim,
            limit=10,
        )

        print(f"Results found: {len(results)}\n")

        for index, result in enumerate(results, start=1):

            print("-" * 70)
            print(f"{index}. {result['title']}")
            print(f"Domain: {result['domain']}")
            print(f"URL: {result['url']}")
            print(f"Relevance score: {result['score']}")
            print(f"Content: {result['snippet'][:500]}")

    except RuntimeError as exc:
        print(f"\nSEARCH ERROR: {exc}")
