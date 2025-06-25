"""Utilities for embedding documents into a Qdrant vector database."""

from .qdrant_store import embed_and_store

__all__ = ["embed_and_store"]
