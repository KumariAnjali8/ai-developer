import chromadb

client = chromadb.PersistentClient(path="./chroma")
collection = client.get_or_create_collection("quickstart")

collection.upsert(
    ids=["doc-1", "doc-2"],
    documents=["Chroma stores vectors and metadata.", "Filters narrow candidate sets before ranking."],
    metadatas=[{"topic": "basics"}, {"topic": "search"}],
)

result = collection.query(
    query_texts=["How do filters affect retrieval?"],
    where={"topic": "search"},
    n_results=2,
)

print(result["ids"])