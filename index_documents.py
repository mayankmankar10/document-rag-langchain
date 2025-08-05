#!/usr/bin/env python3
"""
Enhanced Document Indexing Script

This script loads documents from Google Drive, processes them with enhanced
chunking and embedding, then stores them in Qdrant for retrieval.
"""

import os
import sys
import asyncio
import logging
from typing import List, Dict, Any
from datetime import datetime
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Import components
try:
    from loaders.google_drive_loader import GoogleDriveMasterLoader
    from langchain_qdrant import QdrantVectorStore
    from langchain_openai import OpenAIEmbeddings
    from qdrant_client import QdrantClient
    from qdrant_client.models import VectorParams, Distance
    logger.info("✅ Successfully imported core components")
except ImportError as e:
    logger.error(f"❌ Failed to import components: {e}")
    sys.exit(1)

# Try to import enhanced components
try:
    from pipeline.processing.enhanced_chunking import EnhancedChunker, ChunkMetadata
    from pipeline.processing.enhanced_vector_store import EnhancedVectorStoreManager
    ENHANCED_MODE = True
    logger.info("✅ Enhanced processing components available")
except ImportError as e:
    logger.warning(f"⚠️ Enhanced components not available: {e}")
    ENHANCED_MODE = False

class DocumentIndexer:
    """Enhanced document indexing with progress tracking"""
    
    def __init__(self):
        # Configuration from environment
        self.google_drive_folder_id = os.getenv("GOOGLE_DRIVE_FOLDER_ID")
        self.google_credentials_path = os.getenv("GOOGLE_CREDENTIALS_PATH", "credentials.json")
        self.google_token_path = os.getenv("GOOGLE_TOKEN_PATH", "token.json")
        self.qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
        self.collection_name = os.getenv("QDRANT_COLLECTION", "documents")
        self.embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large")
        
        # Validate configuration
        if not self.google_drive_folder_id:
            raise ValueError("GOOGLE_DRIVE_FOLDER_ID not found in environment")
        
        # Initialize components
        self.embeddings = None
        self.vector_store = None
        self.qdrant_client = None
        self.google_loader = None
        self.enhanced_chunker = None
        
        logger.info(f"🔧 Configuration loaded:")
        logger.info(f"   📁 Google Drive Folder: {self.google_drive_folder_id}")
        logger.info(f"   🌐 Qdrant URL: {self.qdrant_url}")
        logger.info(f"   📊 Collection: {self.collection_name}")
        logger.info(f"   🤖 Embedding Model: {self.embedding_model}")
        logger.info(f"   ⚡ Enhanced Mode: {ENHANCED_MODE}")
    
    def initialize_components(self):
        """Initialize all required components"""
        try:
            # Initialize OpenAI embeddings
            self.embeddings = OpenAIEmbeddings(model=self.embedding_model)
            logger.info("✅ OpenAI embeddings initialized")
            
            # Initialize Qdrant client
            self.qdrant_client = QdrantClient(url=self.qdrant_url)
            logger.info("✅ Qdrant client initialized")
            
            # Check if collection exists, create if not
            self._ensure_collection_exists()
            
            # Initialize vector store
            self.vector_store = QdrantVectorStore(
                client=self.qdrant_client,
                collection_name=self.collection_name,
                embeddings=self.embeddings
            )
            logger.info("✅ Vector store initialized")
            
            # Initialize Google Drive loader
            self.google_loader = GoogleDriveMasterLoader(
                folder_id=self.google_drive_folder_id,
                credentials_path=self.google_credentials_path,
                token_path=self.google_token_path,
                split=False  # We'll handle chunking separately
            )
            logger.info("✅ Google Drive loader initialized")
            
            # Initialize enhanced chunker if available
            if ENHANCED_MODE:
                try:
                    self.enhanced_chunker = EnhancedChunker()
                    logger.info("✅ Enhanced chunker initialized")
                except Exception as e:
                    logger.warning(f"⚠️ Enhanced chunker failed to initialize: {e}")
                    self.enhanced_chunker = None
            
        except Exception as e:
            logger.error(f"❌ Failed to initialize components: {e}")
            raise
    
    def _ensure_collection_exists(self):
        """Ensure the Qdrant collection exists"""
        try:
            # Check if collection exists
            collections = self.qdrant_client.get_collections()
            collection_names = [col.name for col in collections.collections]
            
            if self.collection_name not in collection_names:
                logger.info(f"📦 Creating collection: {self.collection_name}")
                
                # Create collection with appropriate vector configuration
                self.qdrant_client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=3072,  # OpenAI text-embedding-3-large dimension
                        distance=Distance.COSINE
                    )
                )
                logger.info(f"✅ Collection '{self.collection_name}' created")
            else:
                logger.info(f"✅ Collection '{self.collection_name}' already exists")
                
        except Exception as e:
            logger.error(f"❌ Failed to ensure collection exists: {e}")
            raise
    
    def load_documents_from_google_drive(self) -> List[Dict[str, Any]]:
        """Load documents from Google Drive"""
        try:
            logger.info("📥 Loading documents from Google Drive...")
            documents = self.google_loader.load()
            logger.info(f"✅ Loaded {len(documents)} documents from Google Drive")
            
            # Convert to dict format for easier processing
            doc_data = []
            for i, doc in enumerate(documents):
                doc_info = {
                    "id": f"gdrive_doc_{i}",
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "source": "google_drive"
                }
                doc_data.append(doc_info)
            
            return doc_data
            
        except Exception as e:
            logger.error(f"❌ Failed to load documents from Google Drive: {e}")
            raise
    
    def process_documents(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Process documents with enhanced chunking"""
        processed_chunks = []
        
        logger.info(f"🔄 Processing {len(documents)} documents...")
        
        for i, doc in enumerate(documents):
            try:
                logger.info(f"📄 Processing document {i+1}/{len(documents)}: {doc['metadata'].get('title', 'Unknown')}")
                
                if ENHANCED_MODE and self.enhanced_chunker:
                    # Use enhanced chunking
                    chunks = self._process_with_enhanced_chunking(doc)
                else:
                    # Use basic chunking
                    chunks = self._process_with_basic_chunking(doc)
                
                processed_chunks.extend(chunks)
                logger.info(f"   ✅ Created {len(chunks)} chunks")
                
            except Exception as e:
                logger.error(f"❌ Failed to process document {i+1}: {e}")
                continue
        
        logger.info(f"✅ Total processed chunks: {len(processed_chunks)}")
        return processed_chunks
    
    def _process_with_enhanced_chunking(self, doc: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Process document with enhanced chunking"""
        # This would use the enhanced chunker from testing branch
        # For now, fall back to basic chunking
        return self._process_with_basic_chunking(doc)
    
    def _process_with_basic_chunking(self, doc: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Process document with basic chunking"""
        from langchain.text_splitter import RecursiveCharacterTextSplitter
        
        # Initialize text splitter
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        
        # Split the document
        texts = text_splitter.split_text(doc['content'])
        
        # Create chunks with metadata
        chunks = []
        for i, text in enumerate(texts):
            chunk = {
                "id": f"{doc['id']}_chunk_{i}",
                "content": text,
                "metadata": {
                    **doc['metadata'],
                    "chunk_id": f"{doc['id']}_chunk_{i}",
                    "chunk_index": i,
                    "total_chunks": len(texts),
                    "source_document_id": doc['id'],
                    "chunk_size": len(text),
                    "processed_at": datetime.now().isoformat()
                }
            }
            chunks.append(chunk)
        
        return chunks
    
    async def embed_and_store_chunks(self, chunks: List[Dict[str, Any]]):
        """Embed and store chunks in Qdrant"""
        logger.info(f"💾 Embedding and storing {len(chunks)} chunks...")
        
        batch_size = 10  # Process in batches to avoid memory issues
        total_stored = 0
        
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            
            try:
                logger.info(f"📊 Processing batch {i//batch_size + 1}/{(len(chunks) + batch_size - 1)//batch_size}")
                
                # Prepare documents for vector store
                documents = []
                for chunk in batch:
                    from langchain_core.documents import Document
                    doc = Document(
                        page_content=chunk['content'],
                        metadata=chunk['metadata']
                    )
                    documents.append(doc)
                
                # Add to vector store
                self.vector_store.add_documents(documents)
                total_stored += len(batch)
                
                logger.info(f"   ✅ Stored {len(batch)} chunks (Total: {total_stored}/{len(chunks)})")
                
            except Exception as e:
                logger.error(f"❌ Failed to store batch {i//batch_size + 1}: {e}")
                continue
        
        logger.info(f"✅ Successfully stored {total_stored} chunks in Qdrant")
        return total_stored
    
    async def index_documents(self):
        """Main indexing process"""
        try:
            logger.info("🚀 Starting document indexing process...")
            
            # Initialize all components
            logger.info("🔧 Initializing components...")
            self.initialize_components()
            
            # Load documents from Google Drive
            logger.info("📥 Loading documents from Google Drive...")
            documents = self.load_documents_from_google_drive()
            
            if not documents:
                logger.warning("⚠️ No documents found in Google Drive folder")
                return
            
            # Process documents (chunking, etc.)
            logger.info("🔄 Processing documents...")
            chunks = self.process_documents(documents)
            
            if not chunks:
                logger.warning("⚠️ No chunks created from documents")
                return
            
            # Embed and store in Qdrant
            logger.info("💾 Embedding and storing chunks...")
            stored_count = await self.embed_and_store_chunks(chunks)
            
            # Verify storage
            logger.info("🔍 Verifying document storage...")
            collection_info = self.qdrant_client.get_collection(self.collection_name)
            points_count = collection_info.points_count
            
            logger.info(f"✅ Indexing complete!")
            logger.info(f"   📊 Documents loaded: {len(documents)}")
            logger.info(f"   📄 Chunks created: {len(chunks)}")
            logger.info(f"   💾 Chunks stored: {stored_count}")
            logger.info(f"   🔢 Total points in collection: {points_count}")
            
        except Exception as e:
            logger.error(f"❌ Document indexing failed: {e}")
            raise

def main():
    """Main function"""
    try:
        # Create indexer
        indexer = DocumentIndexer()
        
        # Run indexing
        asyncio.run(indexer.index_documents())
        
        print("\n🎉 Document indexing completed successfully!")
        print("📍 You can now test queries that should return actual document sources.")
        print("🌐 Try the UI at: http://localhost:8000")
        
    except KeyboardInterrupt:
        print("\n🛑 Indexing interrupted by user")
    except Exception as e:
        print(f"\n❌ Indexing failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()