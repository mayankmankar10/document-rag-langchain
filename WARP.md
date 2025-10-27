# WARP.md

This file provides guidance to WARP (warp.dev) when working with code in this repository.

## Project Overview

This is a comprehensive Document Retrieval-Augmented Generation (RAG) system built with LangChain, featuring:
- Multi-format document loaders (PDF, DOCX, PPTX, Excel, CSV, images)
- Qdrant vector database for semantic search
- FastAPI backend with web UI
- Hybrid search with optional BM25 and Cohere reranking
- Context-aware conversation management
- Advanced text preprocessing and chunking

## Development Commands

### Installation
```bash
pip install -r requirements.txt
```

### Running the System
```bash
# Start the complete web interface (recommended)
python start_server.py

# Alternative: Direct FastAPI server
uvicorn api:app --host 0.0.0.0 --port 8000
```

### Document Processing
```bash
# Process single documents with master loader
python -m loaders.master_loaders <file_path>

# Process specific file types
python -m loaders.pdf_loader sample.pdf
python -m loaders.docx_loader sample.docx
python -m loaders.pptx_loader sample.pptx
python -m loaders.excel_loader sample.xlsx

# Google Drive folder processing
python -m loaders.google_drive_loader <folder_id> --credentials credentials.json --chunk-size 3000 --chunk-overlap 300

# Text chunking/splitting
python -m text_splitting <file_path> --chunk-size 3000 --chunk-overlap 300 --show-all
```

### Database Operations
```bash
# Index documents for vector search
python index_documents.py
python index_documents_with_retry.py  # Version with retry logic
```

### Testing
```bash
# Health check
curl http://localhost:8000/api/health

# Test UI functionality following
# UI_TESTING_GUIDE.md
```

## Architecture Overview

### Core Components

**Document Loaders** (`loaders/`):
- `master_loaders.py`: Central dispatcher routing files to appropriate loaders
- Specialized loaders for each format with metadata extraction
- Image processing with OCR support (EasyOCR)
- Google Drive integration with OAuth authentication

**Pipeline System** (`pipeline/`):
- **Query Engine**: Context-aware query processing with conversation management
- **Processing**: Enhanced chunking, text preprocessing, source attribution
- **Context Management**: Conversation history and RAG context integration
- **State Management**: Metadata tracking and fingerprinting

**API Layer** (`api.py`):
- Complete RAG pipeline implementation in `SimpleQueryEngine`
- Intelligent source count determination
- Adaptive retrieval with coverage/relevance analysis
- RBAC integration and document access filtering
- WebSocket support for real-time updates

**Vector Storage**:
- Primary: Remote Qdrant at 52.23.202.165:6333
- Fallback: Local Qdrant at localhost:6333
- OpenAI text-embedding-3-large embeddings (3072 dimensions)

### Data Flow

1. **Document Ingestion**: Files → Loaders → Text Preprocessing → Chunking → Vector Store
2. **Query Processing**: User Query → Context Enhancement → Hybrid Search → Reranking → LLM Response → Source Attribution
3. **Conversation**: Session Management → Context Tracking → History Integration

### Configuration

**Environment Variables** (`.env`):
```bash
OPENAI_API_KEY=          # Required: OpenAI API key
COHERE_API_KEY=          # Optional: For reranking
QDRANT_HOST=             # Default: 52.23.202.165 or localhost
QDRANT_PORT=             # Default: 6333
QDRANT_COLLECTION=       # Default: documents
EMBEDDING_MODEL=         # Default: text-embedding-3-large
```

**Key Settings**:
- Chunk size: 1500-3000 characters (configurable)
- Chunk overlap: 300 characters
- Max sources: Intelligently determined (2-10 based on query type)
- Processing timeout: 300 seconds for BM25 indexing

## Architecture Patterns

**Intelligent Source Selection**: The system automatically determines optimal source count based on:
- Query type (factual: 3, comparative: 5, analytical: 6, summarization: 8)
- Query complexity (simple: 0.8x, moderate: 1.0x, complex: 1.3x)
- Content coverage analysis and relevance distribution

**Adaptive Retrieval**: Multi-attempt retrieval with automatic adjustment:
- Coverage score analysis (target: >0.6)
- Relevance distribution evaluation
- Dynamic source count adjustment (2-10 range)

**Fallback Strategy**: Graceful degradation from advanced to basic functionality:
- ContextAwareQueryEngine → SimpleQueryEngine
- Remote Qdrant → Local Qdrant
- Enhanced retrieval → Basic vector search

## Common Development Tasks

**Adding New Document Types**:
1. Create loader in `loaders/` directory
2. Add extension mapping in `master_loaders.py`
3. Update requirements if new dependencies needed

**Modifying Search Behavior**:
- Query optimization: `pipeline/query_engine/`
- Retrieval logic: `enhanced_retrieval.py`, `hybrid_search.py`
- Response generation: `response_generator.py`

**UI Customization**:
- Static files expected in `ui/static/` (referenced but not present)
- API endpoints in `api.py` serve HTML/CSS/JS
- WebSocket endpoints for real-time features

## Known Limitations

- BM25 indexing disabled by default (performance optimization)
- Some advanced pipeline components use mock implementations for deployment
- Static UI files directory structure referenced but not included in current codebase
- Conversation context uses mock implementation for simplified deployment

## Performance Considerations

- Remote Qdrant connection may have 5-15 second query times
- BM25 indexing can take significant time (timeout protection included)
- Intelligent source selection optimizes retrieval efficiency
- Incremental processing reduces memory usage for large document sets

<citations>
<document>
<document_type>RULE</document_type>
<document_id>BycBeXeYgR6GDVZquiIfIn</document_id>
</document>
</citations>