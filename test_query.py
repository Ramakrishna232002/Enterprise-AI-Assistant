from app.embeddings.embedder import get_embeddings
from app.vector_store.pinecone_store import query_index

query = "What is Ramakrishna's experience?"

# convert question into embedding
query_embedding = get_embeddings([query])[0]

# search pinecone
results = query_index(query_embedding, top_k=5)

print("\nTop Results:\n")

for i, res in enumerate(results):
    print(f"\nResult {i+1}:")
    print(res)
