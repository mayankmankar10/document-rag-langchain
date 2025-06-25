# document-rag-langchain

This repository contains a collection of loaders and utilities built on top of [LangChain](https://python.langchain.com). It includes example loaders for various document types and a simple vision tool. A new `text_splitting` module demonstrates how to use LangChain's `RecursiveCharacterTextSplitter` to prepare documents for embedding.
=======

The Google Drive loader can fetch an entire folder and optionally split each document into chunks. Use `--no-split` to disable splitting.
Specify `--output-file` to write all chunks to a Markdown file and `--print-chunks` to also display them on the console.

## Text Splitting

Use the `text_splitting` module to chunk any document prior to embedding. This
leverages LangChain's `RecursiveCharacterTextSplitter` and preserves metadata in
each chunk.

```
python -m text_splitting <path_to_file> --chunk-size 3000 --chunk-overlap 300 --show-all
```

The `--show-all` flag prints every chunk. Without it, only the first few chunks
are previewed. Adjust `--chunk-size` and `--chunk-overlap` as needed.


## Qdrant Integration

The `qdrant_storage` module loads documents from Google Drive, embeds them with `OpenAIEmbeddings` and stores the vectors in a Qdrant collection.

```bash
python -m qdrant_storage <folder_id> --credentials credentials.json --token token.json
```

Set the desired collection and connection options in your `.env` file or via CLI flags. See [Qdrant Embedding Guide](qdrant_embedding.md) for details.
