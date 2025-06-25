from __future__ import annotations
from typing import List, Optional
import os

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

load_dotenv()


def embed_and_store(
    documents: List[Document],
    *,
    collection_name: str = "documents",
    embedding_model: Optional[str] = None,
    qdrant_url: Optional[str] = None,
    qdrant_api_key: Optional[str] = None,
    show_vectors: bool = False,
) -> QdrantVectorStore:
    """Embed documents and store in Qdrant using LangChain's latest integration."""
    model = embedding_model or os.getenv("EMBEDDING_MODEL", "text-embedding-3-large")
    embeddings = OpenAIEmbeddings(model=model)

    # Qdrant client initialization
    client = QdrantClient(
        url=qdrant_url or os.getenv("QDRANT_URL", "http://localhost:6333"),
        api_key=qdrant_api_key or os.getenv("QDRANT_API_KEY"),
    )

    model_dim_map = {
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
    }
    embedding_dim = model_dim_map.get(model, 3072) 

    # Create collection if it doesn't exist
    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=embedding_dim, distance=Distance.COSINE),
        )

    # Initialize vector store
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=embeddings,
    )

    # Add documents to vector store
    vector_store.add_documents(documents)

    if show_vectors:
        for i, doc in enumerate(documents, start=1):
            vec = embeddings.embed_documents([doc.page_content])[0]
            print(f"Document {i} vector ({len(vec)} dims): {vec}")

    return vector_store
