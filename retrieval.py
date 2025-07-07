# retrieval.py

from qdrant_client import QdrantClient
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
import sys


def pretty_print_docs(docs):
    """Helper function for printing documents in a readable format."""
    print(
        f"\n{'-' * 100}\n".join(
            [f"Document {i+1}:\n\n" + d.page_content for i, d in enumerate(docs)]
        )
    )


def main():
    """
    Command-line tool for retrieving top-k relevant document chunks from Qdrant using LangChain's latest APIs.
    Uses CrossEncoderReranker with HuggingFace cross-encoder for improved retrieval quality.
    """
    # --- Configuration ---
    QDRANT_HOST = "52.23.202.165"
    QDRANT_PORT = 6333
    COLLECTION_NAME = "documents"
    INITIAL_K = 20  # Number of initial candidates from Qdrant (as per documentation)
    TOP_N = 5       # Number of reranked results to return

    # --- Initialize Qdrant client ---
    try:
        client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    except Exception as e:
        print(f"Error connecting to Qdrant: {e}")
        sys.exit(1)

    # --- Initialize embedding function (large model) ---
    try:
        embedding_function = OpenAIEmbeddings(model="text-embedding-3-large")
    except Exception as e:
        print(f"Error initializing embedding model: {e}")
        sys.exit(1)

    # --- Connect to Qdrant via LangChain ---
    try:
        vectorstore = QdrantVectorStore(
            client=client,
            collection_name=COLLECTION_NAME,
            embedding=embedding_function
        )
    except Exception as e:
        print(f"Error initializing QdrantVectorStore: {e}")
        sys.exit(1)

    # --- Base retriever (vector search) ---
    try:
        base_retriever = vectorstore.as_retriever(
            search_kwargs={"k": INITIAL_K}
        )
    except Exception as e:
        print(f"Error initializing base retriever: {e}")
        sys.exit(1)

    # --- Cross-encoder reranker setup (following latest documentation) ---
    try:
        model = HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-base")
        compressor = CrossEncoderReranker(model=model, top_n=TOP_N)
    except Exception as e:
        print(f"Error initializing cross-encoder reranker: {e}")
        sys.exit(1)

    # --- Contextual compression retriever ---
    try:
        compression_retriever = ContextualCompressionRetriever(
            base_compressor=compressor,
            base_retriever=base_retriever
        )
    except Exception as e:
        print(f"Error initializing compression retriever: {e}")
        sys.exit(1)

    # --- Get user query ---
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    else:
        query = input("Enter your search query: ")

    # --- Perform retrieval with reranking and compression ---
    print(f"\nRetrieving top {TOP_N} reranked results with cross-encoder compression...\n")
    try:
        results = compression_retriever.invoke(query)
    except Exception as e:
        print(f"Error during retrieval: {e}")
        sys.exit(1)

    # --- Print results using the helper function ---
    if not results:
        print("No results found.")
        return
    
    print(f"Retrieved {len(results)} documents after cross-encoder reranking:")
    pretty_print_docs(results)


if __name__ == "__main__":
    main() 