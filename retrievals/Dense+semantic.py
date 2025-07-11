# Enhanced retrieval.py using LangChain's latest invoke() method and GPT-based relevance grader

from qdrant_client import QdrantClient
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import EmbeddingsFilter
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document

import sys
import openai
import os
from dotenv import load_dotenv

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY not found in environment. Please set it in your .env file.")
openai.api_key = OPENAI_API_KEY
OUTPUT_FILE = "dense_semantic_output.txt"

def evaluate_relevance(query: str, results: list[Document]):
    """
    Ask GPT-4 to grade relevance from 1 (not relevant) to 5 (very relevant).
    """
    if not results:
        print("No documents to evaluate.")
        return []

    llm = ChatOpenAI(model="gpt-4", temperature=0)
    print("\nEvaluating relevance of each result:\n")
    grading_lines = []
    grading_lines.append("\nEvaluating relevance of each result using GPT-4:\n")

    for i, doc in enumerate(results):
        text = doc.page_content[:1000]  # truncate to avoid token overflow
        prompt = (
            f"You are evaluating document relevance.\n"
            f"Question: \"{query}\"\n"
            f"Document Content: \"{text}\"\n"
            f"Rate the relevance of the document to the question on a scale of 1 (not relevant) to 5 (very relevant).\n"
            f"Then explain your reasoning.\n"
            f"Respond in the format: Score: <number>\nReasoning: <text>"
        )
        response = llm.invoke(prompt).content.strip()
        print(f"Result {i+1} Evaluation:\n{response}\n{'-'*60}")
        grading_lines.append(f"Result {i+1} Evaluation:\n{response}\n{'-'*60}")
    return grading_lines


def main():
    """
    Command-line tool for retrieving top-k relevant document chunks from Qdrant using LangChain's latest APIs.
    Uses EmbeddingsFilter and GPT-4 to assess retrieval accuracy.
    """
    # --- Configuration ---
    QDRANT_HOST = "52.23.202.165"
    QDRANT_PORT = 6333
    COLLECTION_NAME = "documents"
    FETCH_K = 10  # Number of results to fetch before filtering
    FINAL_K = 5   # Final results after filtering

    # --- Initialize Qdrant client ---
    try:
        client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    except Exception as e:
        print(f"Error connecting to Qdrant: {e}")
        sys.exit(1)

    # --- Initialize embedding function ---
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

    # --- Initialize retriever with EmbeddingsFilter ---
    try:
        base_retriever = vectorstore.as_retriever(search_kwargs={"k": FETCH_K})

        reranker = EmbeddingsFilter(embeddings=embedding_function, similarity_threshold=0.5)
        retriever = ContextualCompressionRetriever(base_compressor=reranker, base_retriever=base_retriever)
    except Exception as e:
        print(f"Error initializing compression retriever: {e}")
        sys.exit(1)

    # --- Get user query ---
    if len(sys.argv) > 1:
        user_query = " ".join(sys.argv[1:])
    else:
        user_query = input("Enter your search query: ")

    # --- Perform retrieval ---
    print(f"\nRetrieving top {FINAL_K} results...\n")
    try:
        results = retriever.invoke(user_query)[:FINAL_K]
    except Exception as e:
        print(f"Error during retrieval: {e}")
        sys.exit(1)

    # --- Prepare context for LLM ---
    if not results:
        print("No results found.")
        with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
            f.write(f"\n{'='*80}\nQuery: {user_query}\nNo results found.\n")
        return

    top_chunks = [doc.page_content for doc in results]
    context = "\n\n".join(top_chunks)
    prompt = f"""You are an expert assistant. Use the following context to answer the user's question.\n\nContext:\n{context}\n\nQuestion: {user_query}\nAnswer:"""

    # --- Call OpenAI GPT-4o ---
    try:
        response = openai.ChatCompletion.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=512,
            temperature=0.2
        )
        llm_answer = response['choices'][0]['message']['content']
    except Exception as e:
        print(f"Error during OpenAI completion: {e}")
        llm_answer = "[OpenAI completion failed]"

    # --- Print and save output ---
    output_lines = []
    output_lines.append("\n" + "="*80)
    output_lines.append(f"Query: {user_query}")
    output_lines.append(f"Top {len(results)} filtered documents:")
    for i, doc in enumerate(results, 1):
        output_lines.append(f"\nDocument {i}:")
        output_lines.append(f"Content: {doc.page_content}")
        output_lines.append(f"Metadata: {doc.metadata}")
        output_lines.append("-" * 60)
    output_lines.append("\nLLM Response:\n" + llm_answer)
    print("\n".join(output_lines[1:]))

    with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
        f.write("\n".join(output_lines) + "\n")


if __name__ == "__main__":
    main()
