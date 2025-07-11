import os
import sys
from langchain_qdrant import QdrantVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_cohere import CohereRerank
from dotenv import load_dotenv
import openai
from rank_bm25 import BM25Okapi

# --- OUTPUT FILE DEFINITION (top-level) ---
OUTPUT_FILE = "cohere_rerank_output.txt"

# --- Load environment variables ---
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
COHERE_API_KEY = os.getenv("COHERE_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY not found in environment. Please set it in your .env file.")
if not COHERE_API_KEY:
    raise ValueError("COHERE_API_KEY not found in environment. Please set it in your .env file.")
openai.api_key = OPENAI_API_KEY
os.environ["COHERE_API_KEY"] = COHERE_API_KEY

# --- Configuration ---
QDRANT_HOST = "52.23.202.165"
QDRANT_PORT = 6333
COLLECTION_NAME = "documents"
EMBEDDING_MODEL = "text-embedding-3-large"

# --- Initialize Qdrant vector store (dense only) ---
try:
    qdrant = QdrantVectorStore.from_existing_collection(
        collection_name=COLLECTION_NAME,
        embedding=OpenAIEmbeddings(model=EMBEDDING_MODEL),
        url=f"http://{QDRANT_HOST}:{QDRANT_PORT}",
    )
except Exception as e:
    print(f"Error initializing Qdrant: {e}")
    sys.exit(1)

# --- Load all docs for BM25 (once, at startup) ---
print("Loading all documents for BM25 index...")
all_docs = qdrant.similarity_search("", k=10000)  # get all docs (or use your own loader)
bm25_corpus = [doc.page_content.split() for doc in all_docs]
bm25 = BM25Okapi(bm25_corpus)

# --- Hybrid Retrieval Function ---
def hybrid_retrieve(query, top_k=20, bm25_k=20):
    # Dense retrieval
    dense_docs = qdrant.similarity_search(query, k=top_k)
    # Sparse retrieval (BM25)
    query_tokens = query.split()
    bm25_scores = bm25.get_scores(query_tokens)
    bm25_indices = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:bm25_k]
    sparse_docs = [all_docs[i] for i in bm25_indices if bm25_scores[i] > 0]
    # Combine and deduplicate
    seen = set()
    combined = []
    for doc in dense_docs + sparse_docs:
        key = (doc.page_content, str(doc.metadata))
        if key not in seen:
            combined.append(doc)
            seen.add(key)
    return combined[:top_k]

# --- Cohere Rerank Function ---
def cohere_rerank(query, docs, top_n=5):
    from cohere import Client as CohereClient
    co = CohereClient(COHERE_API_KEY)
    texts = [doc.page_content for doc in docs]
    if not texts:
        return []
    rerank_results = co.rerank(query=query, documents=texts, top_n=top_n)
    top_indices = [r.index for r in rerank_results.results]
    return [docs[i] for i in top_indices]

# --- Main logic ---
def main():
    if len(sys.argv) > 1:
        user_query = " ".join(sys.argv[1:])
    else:
        user_query = input("Query: ").strip()
        if user_query.lower() in {"exit", "quit"}:
            print("Exiting.")
            sys.exit(0)

    # --- Hybrid retrieval ---
    try:
        retrieved_docs = hybrid_retrieve(user_query, top_k=20, bm25_k=20)
    except Exception as e:
        print(f"Error during hybrid retrieval: {e}")
        sys.exit(1)

    if not retrieved_docs:
        print("No relevant documents found.\n")
        with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
            f.write(f"\n{'='*80}\nQuery: {user_query}\nNo relevant documents found.\n")
        sys.exit(0)

    # --- Cohere rerank ---
    try:
        top_docs = cohere_rerank(user_query, retrieved_docs, top_n=5)
    except Exception as e:
        print(f"Error during Cohere rerank: {e}")
        sys.exit(1)

    if not top_docs:
        print("No relevant documents after reranking.\n")
        with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
            f.write(f"\n{'='*80}\nQuery: {user_query}\nNo relevant documents after reranking.\n")
        sys.exit(0)

    # --- Prepare context for LLM ---
    def chunk_header(doc):
        meta = doc.metadata
        file_name = meta.get('drive_file_name') or meta.get('file_name') or meta.get('source') or 'Unknown file'
        section = ''
        if meta.get('slide_number'):
            section = f" | Slide: {meta['slide_number']}"
        elif meta.get('page'):
            section = f" | Page: {meta['page']}"
        elif meta.get('section_title'):
            section = f" | Section: {meta['section_title']}"
        elif meta.get('sheet_name'):
            section = f" | Sheet: {meta['sheet_name']}"
        
        # Add heading/title if available
        heading = ''
        if meta.get('heading'):
            heading = f" | Title: {meta['heading']}"
        elif meta.get('slide_title'):
            heading = f" | Title: {meta['slide_title']}"
        elif meta.get('page_heading'):
            heading = f" | Title: {meta['page_heading']}"
        elif meta.get('section_heading'):
            heading = f" | Title: {meta['section_heading']}"
        
        chunk_type = meta.get('content_type') or meta.get('chunk_type') or 'unknown_type'
        doc_type = meta.get('document_type') or meta.get('file_type') or 'unknown_doc_type'
        
        # Add extraction methods if available
        extraction_info = ''
        if meta.get('extraction_methods'):
            extraction_info = f" | Extracted via: {meta['extraction_methods']}"
        
        # Add related images info if available
        images_info = ''
        if meta.get('related_images'):
            image_count = len(meta['related_images'])
            images_info = f" | Related images: {image_count}"
        
        return f"[File: {file_name}{section}{heading} | Type: {doc_type}/{chunk_type}{extraction_info}{images_info}]"

    top_chunks = [f"{chunk_header(doc)}\n{doc.page_content}" for doc in top_docs]
    context = "\n\n".join(top_chunks)
    
    # Enhanced prompt that specifically mentions metadata usage
    prompt = f"""You are an expert assistant. Use the following context to answer the user's question.

IMPORTANT CONTEXT INFORMATION:
- Each chunk includes metadata in brackets showing: [File: filename | Location | Title | Type | Extraction method]
- The context may include slide text, image/diagram descriptions, OCR-extracted text, or table data
- Pay attention to the extraction methods (text_shapes, ocr, vision_ai) as they indicate content source
- Use the most relevant information, whether it comes from text, images, or structured data
- Always cite the file name, section/slide/page, and type in your answer
- If content was extracted via OCR or Vision AI, it may contain visual elements like charts or diagrams

Context:
{context}

Question: {user_query}
Answer (with detailed source attribution):"""

    # --- Call OpenAI GPT-4o ---
    try:
        response = openai.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=512,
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
    output_lines.append(f"Top {len(top_docs)} reranked documents:")
    for i, doc in enumerate(top_docs, 1):
        output_lines.append(f"\nDocument {i}:")
        output_lines.append(f"Source: {chunk_header(doc)}")
        output_lines.append(f"Content: {doc.page_content}")
        output_lines.append(f"Metadata: {doc.metadata}")
        output_lines.append("-" * 60)
    output_lines.append("\nLLM Response (with source):\n" + llm_answer)
    print("\n".join(output_lines[1:]))

    # --- Save output to file ---
    with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
        f.write("\n".join(output_lines) + "\n")

if __name__ == "__main__":
    main()
