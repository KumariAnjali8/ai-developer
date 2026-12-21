
import os

import chromadb
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

load_dotenv()

reader = PdfReader("Anjali_Kumari_Resume (6).pdf")
text = ""
for page in reader.pages:
    text += page.extract_text() or ""


splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_text(text)


model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
embeddings = model.encode(chunks).tolist()


db = chromadb.PersistentClient(path="./chroma")
collection = db.get_or_create_collection("resume")
collection.upsert(
    ids=[f"chunk-{i}" for i in range(len(chunks))],
    documents=chunks,
    embeddings=embeddings,
)

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)


while True:
    question = input("You: ")
    if question.lower() == "stop":
        print("Goodbye!")
        break

    query_embedding = model.encode([question]).tolist()
    result = collection.query(query_embeddings=query_embedding, n_results=3)
    context = "\n\n".join(result["documents"][0])

    response = client.responses.create(
        model="openai/gpt-oss-20b",
        instructions="Answer using only resume.",
        input=f"Resume context:\n{context}\n\nQuestion: {question}",
    )
    print("Assistant:", response.output_text)
