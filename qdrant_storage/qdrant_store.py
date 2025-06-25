from __future__ import annotations

from typing import List, Optional
import os

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_community.vectorstores import Qdrant
from qdrant_client import QdrantClient
from langchain_community.embeddings import OpenAIEmbeddings

load_dotenv()


def get_qdrant_client(url: Optional[str] = None, api_key: Optional[str] = None) -> QdrantClient:
    """Create a Qdrant client using environment variables if not provided."""
    url = url or os.getenv("QDRANT_URL", "http://localhost:6333")
    api_key = api_key or os.getenv("QDRANT_API_KEY")
    return QdrantClient(url=url, api_key=api_key)


def embed_and_store(
    documents: List[Document],
    *,
    collection_name: str = "documents",
    embedding_model: Optional[str] = None,
    qdrant_url: Optional[str] = None,
    qdrant_api_key: Optional[str] = None,
    show_vectors: bool = False,
) -> Qdrant:
    """Embed documents and store them in Qdrant.

    Parameters
    ----------
    documents : List[Document]
        Documents to embed and store.
    collection_name : str, optional
        Name of the Qdrant collection, by default "documents".
    embedding_model : str, optional
        Embedding model name for ``OpenAIEmbeddings``. If ``None`` uses
        ``EMBEDDING_MODEL`` from environment or OpenAI default.
    qdrant_url : str, optional
        Qdrant server URL. Defaults to ``QDRANT_URL`` in env or localhost.
    qdrant_api_key : str, optional
        API key for Qdrant Cloud. Defaults to ``QDRANT_API_KEY`` env.
    show_vectors : bool, optional
        Whether to print the embedding vectors.
    """
    model = embedding_model or os.getenv("EMBEDDING_MODEL")
    embeddings = OpenAIEmbeddings(model=model) if model else OpenAIEmbeddings()

    client = get_qdrant_client(qdrant_url, qdrant_api_key)

    vectorstore = Qdrant.from_documents(
        documents,
        embeddings,
        client=client,
        collection_name=collection_name,
    )

    if show_vectors:
        for i, doc in enumerate(documents, start=1):
            vec = embeddings.embed_documents([doc.page_content])[0]
            print(f"Document {i} vector ({len(vec)} dims): {vec}")

    return vectorstore
