"""Utilities for embedding documents into a Qdrant vector database."""

from .qdrant_store import embed_and_store, get_qdrant_client

__all__ = ["embed_and_store", "get_qdrant_client"]
