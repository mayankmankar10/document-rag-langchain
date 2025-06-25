"""CLI tool to load Google Drive documents, embed them and store in Qdrant."""
import argparse
import os

from .qdrant_store import embed_and_store
from loaders.google_drive_loader import GoogleDriveMasterLoader
from dotenv import load_dotenv

load_dotenv()


def main() -> int:
    parser = argparse.ArgumentParser(description="Embed Google Drive docs into Qdrant")
    parser.add_argument("folder_id", help="ID of the Google Drive folder")
    parser.add_argument("--credentials", default="credentials.json", help="Path to OAuth credentials")
    parser.add_argument("--token", default="token.json", help="Path to OAuth token")
    parser.add_argument("--collection", default=os.getenv("QDRANT_COLLECTION", "documents"), help="Qdrant collection name")
    parser.add_argument("--show-embeddings", action="store_true", help="Print embedding vectors")
    args = parser.parse_args()

    loader = GoogleDriveMasterLoader(
        args.folder_id,
        credentials_path=args.credentials,
        token_path=args.token,
    )
    documents = loader.load()

    embed_and_store(
        documents,
        collection_name=args.collection,
        show_vectors=args.show_embeddings,
    )
    print(f"Stored {len(documents)} documents in collection '{args.collection}'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
