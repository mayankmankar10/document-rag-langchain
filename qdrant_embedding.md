# Qdrant Embedding Guide

This document explains how to embed documents using LangChain and store them in a Qdrant vector database.

## Configuration

Create a `.env` file in the project root (or update the existing one) with the following variables:

```bash
# Embedding model to use with OpenAI
EMBEDDING_MODEL="text-embedding-3-small"

# Qdrant connection settings
QDRANT_URL="http://localhost:6333"        # Change if using Qdrant Cloud
QDRANT_API_KEY="your_qdrant_api_key"      # Optional for local instances
QDRANT_COLLECTION="documents"             # Default collection name
```

The embedding code uses `OpenAIEmbeddings` from LangChain, so ensure you also set the `OPENAI_API_KEY` value as shown in `.env.example`.

## Embedding Google Drive Documents

Use the `qdrant_storage` module to load files from a Google Drive folder, embed them and store the vectors in Qdrant.

```bash
python -m qdrant_storage <folder_id> \
  --credentials credentials.json --token token.json \
  --collection my_collection --show-embeddings
```

- `folder_id` – the ID of the Google Drive folder to process.
- `--collection` – name of the Qdrant collection (defaults to `QDRANT_COLLECTION`).
- `--show-embeddings` – print the generated vectors to the console.

All documents are first loaded via `GoogleDriveMasterLoader`, which internally uses the `text_splitting` utilities to create manageable chunks. Each chunk is stored in Qdrant along with its metadata for later hybrid or semantic search.

## Viewing Stored Embeddings

Passing the `--show-embeddings` flag prints each vector to the terminal. You can also inspect your collection directly with Qdrant's dashboard or API tools to verify the stored vectors and metadata.

This setup enables both semantic and hybrid search capabilities on your documents in a production-grade Qdrant database.
