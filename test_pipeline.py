from app.ingestion.document_loader import load_document
from app.processing.text_chunker import chunk_text
from app.embeddings.embedder import get_embeddings
from app.vector_store.pinecone_store import upsert_embeddings

# 1. Load document
text = load_document("data/raw/ram.pdf")

# 2. Chunk text
chunks = chunk_text(text)

# 3. Create embeddings
embeddings = get_embeddings(chunks)

# 4. Upload to Pinecone
upsert_embeddings(embeddings, chunks)
