# rag_pipeline.py
from app.ingestion.document_loader import load_document
from app.embeddings.embedder import get_embeddings
from app.vector_store.pinecone_store import upsert_embeddings, query_index
from gpt4all import GPT4All
from pathlib import Path
import re

# Load Local GPT4All Model (first run downloads ~4GB)
llm = GPT4All(model_name="mistral-7b-instruct-v0.1.Q4_0.gguf")


# -----------------------------
# Document ingestion
# -----------------------------
def ingest_documents(folder_path: str):
    folder = Path(folder_path)
    for file_path in folder.glob("*"):
        if file_path.name.startswith("."):
            continue  # skip hidden files
        text = load_document(str(file_path))
        if not text.strip():
            print(f"Skipping empty file: {file_path}")
            continue
        # Chunking text
        chunks = chunk_text(text, chunk_size=150, overlap=50)
        embeddings = get_embeddings(chunks)
        upsert_embeddings(embeddings, chunks, metadata={"file_name": file_path.stem})
        print(f"Processed: {file_path.name}")


# -----------------------------
# Simple chunking function
# -----------------------------
def chunk_text(text, chunk_size=150, overlap=50):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
        i += chunk_size - overlap
    return chunks


# -----------------------------
# Hybrid RAG pipeline
# -----------------------------
def answer_question(query: str, top_k: int = 5) -> str:
    # 1️⃣ Embed query
    query_embedding = get_embeddings([query])[0]

    # 2️⃣ Retrieve top-k chunks
    retrieved_chunks = query_index(query_embedding, top_k=top_k)
    if not retrieved_chunks:
        return "I don't know."
    context = "\n".join(retrieved_chunks)

    # 3️⃣ Structured extraction for common factual queries
    structured_keywords = ["email", "phone", "profile", "job title", "experience"]
    if any(word in query.lower() for word in structured_keywords):
        # Extract email
        email_match = re.search(r'[\w\.-]+@[\w\.-]+', context)
        email = email_match.group(0) if email_match else "Not Found"

        # Extract phone
        phone_match = re.search(r'\+?\d{7,15}', context)
        phone = phone_match.group(0) if phone_match else "Not Found"

        # Extract job title
        job_title = None
        if "Machine Learning Engineer" in context:
            job_title = "Machine Learning Engineer"
        elif "Data Scientist" in context:
            job_title = "Data Scientist"
        else:
            job_title = "Not Found"

        # Extract experience
        exp_match = re.search(r'\d+\+?\s+years', context)
        experience = exp_match.group(0) if exp_match else "Not Found"

        return f"Sure! {job_title} with {experience}. Email: {email}. Phone: {phone}."

    # 4️⃣ Conversational prompt for open-ended questions
    prompt = f"""
You are a friendly AI assistant.
Answer the question using ONLY the context below.
Keep it concise, accurate, and interactive.

Context:
{context}

Question:
{query}

Answer:
"""
    response = llm.generate(prompt, max_tokens=80, temp=0.3)
    return response.strip()


# -----------------------------
# Testing
# -----------------------------
if __name__ == "__main__":
    # 1️⃣ Ingest all documents (PDF, TXT, DOCX, CSV)
    ingest_documents("data/raw")

    # 2️⃣ Ask questions
    questions = [
        "What is Ramakrishna's email and phone?",
        "What is Ramakrishna's profile?",
        "How much experience does he have?"
    ]
    for q in questions:
        ans = answer_question(q)
        print(f"\nQ: {q}\nA: {ans}\n{'-'*50}")
