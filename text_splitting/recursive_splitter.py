from __future__ import annotations

from typing import List
from langchain.schema import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

DEFAULT_CHUNK_SIZE = 3000  # characters, roughly fits OpenAI context
DEFAULT_CHUNK_OVERLAP = 300


def split_documents(
    docs: List[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Document]:
    """Split documents using :class:`RecursiveCharacterTextSplitter`.

    Parameters
    ----------
    docs : List[Document]
        Documents to split.
    chunk_size : int, optional
        Maximum characters per chunk, by default ``DEFAULT_CHUNK_SIZE``.
    chunk_overlap : int, optional
        Overlap between chunks, by default ``DEFAULT_CHUNK_OVERLAP``.

    Returns
    -------
    List[Document]
        New documents with preserved metadata.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(docs)
