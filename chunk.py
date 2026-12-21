from langchain_text_splitters import RecursiveCharacterTextSplitter

with open("notes.txt", "r", encoding="utf-8") as file:
    document = file.read()
text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=0)
texts = text_splitter.split_text(document)
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

embeddings1 = model.encode(texts).tolist()


import chromadb

client = chromadb.PersistentClient(path="./chroma")
collection = client.get_or_create_collection(name="quickstart")

ids=[f"doc-{i}" for i in range (len(texts))]

collection.upsert(
    ids=ids,
    documents=texts,
    embeddings=embeddings1,
)

query="what is rag?"
embeddings2 = model.encode([query]).tolist()
result = collection.query(
    query_embeddings=embeddings2,
    n_results=2,
)

for doc in result["documents"][0]:
    print(doc)

print(texts)