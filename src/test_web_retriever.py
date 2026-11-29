from src.web_retriever import retrieve_wikipedia_evidence


claim = "India landed Chandrayaan-3 on the Moon in 2023"

documents = retrieve_wikipedia_evidence(claim)

print(f"\nDocuments retrieved: {len(documents)}\n")

for index, document in enumerate(documents, start=1):
    print("=" * 70)
    print(f"{index}. {document['title']}")
    print(f"URL: {document['url']}")
    print(f"Source: {document['source']}")
    print(f"Text preview: {document['text'][:500]}")
    print()