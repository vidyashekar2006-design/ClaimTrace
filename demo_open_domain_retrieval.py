from src.open_domain_retrieval import (
    retrieve_open_domain_evidence,
)


claim = "India landed Chandrayaan-3 on the Moon in 2023"

print("\nSearching for live evidence...\n")

results = retrieve_open_domain_evidence(
    claim,
    top_k=5,
    method="hybrid",
)

print(f"Evidence results: {len(results)}\n")

for result in results:
    print("=" * 70)
    print(f"Title: {result.get('title')}")
    print(f"Source: {result.get('source')}")
    print(f"URL: {result.get('url')}")
    print(f"Retrieval method: {result.get('retrieval_method')}")
    print(f"Score: {result.get('score')}")

    print("\nEvidence:")
    print(result.get("text", "")[:600])
    print()