# retrieval.py

from qdrant_client import QdrantClient
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
import sys
import openai
import os
from dotenv import load_dotenv

# --- Load API key from .env ---
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY not found in environment. Please set it in your .env file.")
openai.api_key = OPENAI_API_KEY

OUTPUT_FILE = "retrieval_output.txt"

def pretty_print_docs(docs):
    """Helper function for printing documents in a readable format."""
    print(
        f"\n{'-' * 100}\n".join(
            [f"Document {i+1}:\n\n" + d.page_content for i, d in enumerate(docs)]
        )
    )

def gpt_score_chunk(query, chunk_content, openai_api_key=None):
    """
    Use OpenAI GPT to score the relevance of a chunk to the query.
    Returns a tuple: (score, reasoning)
    """
    prompt = f"""
You are an expert assistant evaluating the relevance of a document chunk to a user's question.

Question: {query}
Document Chunk: {chunk_content}

Score the relevance from 1 (not relevant) to 5 (highly relevant) and explain your reasoning. Respond in this format:
Score: <number>
Reasoning: <short explanation>
"""
    try:
        response = openai.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2
        )
        content = response.choices[0].message.content
        # Parse score and reasoning
        score_line = next((line for line in content.splitlines() if line.strip().lower().startswith("score:")), None)
        reasoning_line = next((line for line in content.splitlines() if line.strip().lower().startswith("reasoning:")), None)
        score = int(score_line.split(":")[1].strip()) if score_line else None
        reasoning = reasoning_line.split(":", 1)[1].strip() if reasoning_line else content
        return score, reasoning
    except Exception as e:
        return None, f"[GPT scoring failed: {e}]"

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
    TOP_N = 5    # Number of reranked results to return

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
        user_query = " ".join(sys.argv[1:])
    else:
        user_query = input("Enter your search query: ")

    # --- Perform retrieval with reranking and compression ---
    print(f"\nRetrieving top {TOP_N} reranked results with cross-encoder compression...\n")
    try:
        results = compression_retriever.invoke(user_query)
    except Exception as e:
        print(f"Error during retrieval: {e}")
        sys.exit(1)

    # --- Prepare context for LLM ---
    if not results:
        print("No results found.")
        return

    top_chunks = [doc.page_content for doc in results]
    context = "\n\n".join(top_chunks)
    prompt = f"""You are an expert assistant. Use the following context to answer the user's question.\n\nContext:\n{context}\n\nQuestion: {user_query}\nAnswer:"""

    # --- Call OpenAI GPT-4o ---
    try:
        response = openai.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt}
            ],
            #max_tokens=1024,
            temperature=0.2
        )
        llm_answer = response.choices[0].message.content
    except Exception as e:
        print(f"Error during OpenAI completion: {e}")
        llm_answer = "[OpenAI completion failed]"

    # --- Print and save output ---
    output_lines = []
    output_lines.append("\n" + "="*80)
    output_lines.append(f"Query: {user_query}")
    output_lines.append(f"Top {len(results)} reranked documents:")
    for i, doc in enumerate(results, 1):
        output_lines.append(f"\nDocument {i}:")
        output_lines.append(f"Content: {doc.page_content}")
        output_lines.append(f"Metadata: {doc.metadata}")
        # --- GPT-based scoring ---
        score, reasoning = gpt_score_chunk(user_query, doc.page_content)
        output_lines.append(f"Score: {score}")
        output_lines.append(f"Reasoning: {reasoning}")
        output_lines.append("-" * 60)
    output_lines.append("\nLLM Response:\n" + llm_answer)
    print("\n".join(output_lines[1:]))

    with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
        f.write("\n".join(output_lines) + "\n")

if __name__ == "__main__":
    main() 