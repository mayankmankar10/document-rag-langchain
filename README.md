# document-rag-langchain

This repository contains a collection of loaders and utilities built on top of [LangChain](https://python.langchain.com). It includes example loaders for various document types and a simple vision tool. A new `text_splitting` module demonstrates how to use LangChain's `RecursiveCharacterTextSplitter` to prepare documents for embedding.
=======

The Google Drive loader now supports automatic text splitting, ensuring all loaded documents are chunked consistently before embedding.

## Text Splitting

Use the `text_splitting` module to chunk any document prior to embedding. This
leverages LangChain's `RecursiveCharacterTextSplitter` and preserves metadata in
each chunk.

```
python -m text_splitting <path_to_file> --chunk-size 3000 --chunk-overlap 300 --show-all
```

The `--show-all` flag prints every chunk. Without it, only the first few chunks
are previewed. Adjust `--chunk-size` and `--chunk-overlap` as needed.

