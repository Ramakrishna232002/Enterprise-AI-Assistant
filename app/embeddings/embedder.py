# app/embeddings/embedder.py
import os
from openai import OpenAI

# Initialize client with system API key
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def get_embeddings(texts):
    """
    Generate embeddings using OpenAI v1 API.
    Accepts a string or a list of strings.
    """
    if isinstance(texts, str):
        texts = [texts]

    response = client.embeddings.create(
        model="text-embedding-3-small",  # you can also use text-embedding-3-large
        input=texts
    )

    embeddings = [item.embedding for item in response.data]
    return embeddings
