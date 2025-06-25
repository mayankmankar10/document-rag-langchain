"""CLI for recursively splitting documents."""
import argparse

from loaders.master_loaders import load_file
from .recursive_splitter import split_documents, DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP


def main() -> int:
    parser = argparse.ArgumentParser(description="Split documents for embedding")
    parser.add_argument("file", help="Path to the file to split")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, help="Chunk size in characters")
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP, help="Chunk overlap in characters")
    args = parser.parse_args()

    docs = load_file(args.file)
    chunks = split_documents(docs, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)

    print(f"Created {len(chunks)} chunks")
    for i, chunk in enumerate(chunks[:3]):
        print("---")
        print("metadata:", chunk.metadata)
        preview = chunk.page_content.replace("\n", " ")[:200]
        print("preview:", preview + ("..." if len(chunk.page_content) > 200 else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
