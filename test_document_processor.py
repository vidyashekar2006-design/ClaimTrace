from src.web_retriever import retrieve_wikipedia_evidence
from src.document_processor import process_documents


claim = "India landed Chandrayaan-3 on the Moon in 2023"

print("\nRetrieving documents...")

documents = retrieve_wikipedia_evidence(
    claim,
    search_limit=3,
)

print(f"Documents retrieved: {len(documents)}")

passages = process_documents(documents)

print(f"Passages created: {len(passages)}\n")

for passage in passages[:5]:

    print("=" * 70)

    print(f"ID: {passage['id']}")
    print(f"Title: {passage['title']}")
    print(f"Source: {passage['source']}")
    print(f"Quality: {passage['quality_score']}")
    print(f"URL: {passage['url']}")
    print()

    print(passage["text"][:500])
    print()