from src.open_domain_pipeline import (
    verify_open_domain_claim,
)


claim = "India landed Chandrayaan-3 on the Moon in 2023"

print("\nVerifying claim...\n")

result = verify_open_domain_claim(
    claim,
    top_k=5,
)

print("=" * 70)

print(f"CLAIM: {result['claim']}")
print(f"\nFINAL VERDICT: {result['display_verdict']}")
print(f"CONFIDENCE: {result['confidence']:.2%}")

print("\nPROBABILITIES:")

for label, score in result.get(
    "probabilities",
    {},
).items():

    print(f"{label}: {score:.2%}")


print("\n" + "=" * 70)
print("EVIDENCE USED")

for index, evidence in enumerate(
    result["evidence"],
    start=1,
):

    print("\n" + "-" * 70)

    print(f"{index}. {evidence.get('title')}")
    print(f"Source: {evidence.get('source')}")
    print(f"URL: {evidence.get('url')}")

    print("\nEvidence:")
    print(evidence.get("text", "")[:400])