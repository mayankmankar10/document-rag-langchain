#!/usr/bin/env python3
"""
Enhanced Document Indexing Script with Rate Limit Handling

This script loads documents from Google Drive with retry logic for OpenAI API rate limits.
"""

import os
import sys
import asyncio
import logging
import time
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
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    from langchain_core.documents import Document
    logger.info("✅ Successfully imported core components")
except ImportError as e:
    logger.error(f"❌ Failed to import components: {e}")
    sys.exit(1)

class RateLimitedDocumentIndexer:
    """Document indexer with rate limit handling and progress persistence"""
    
    def __init__(self):
        # Configuration from environment
        self.google_drive_folder_id = os.getenv("GOOGLE_DRIVE_FOLDER_ID")
        self.google_credentials_path = os.getenv("GOOGLE_CREDENTIALS_PATH", "credentials.json")
        self.google_token_path = os.getenv("GOOGLE_TOKEN_PATH", "token.json")
        self.qdrant_url = os.getenv("QDRANT_URL", "http://52.23.202.165:6333")
        self.collection_name = os.getenv("QDRANT_COLLECTION", "documents")
        self.embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large")
        
        # Rate limiting settings
        self.batch_size = 5  # Smaller batches to avoid rate limits
        self.delay_between_batches = 2  # 2 seconds between batches
        self.max_retries = 3
        self.base_delay = 1
        
        # Progress tracking
        self.progress_file = "indexing_progress.json"
        
        # Validate configuration
        if not self.google_drive_folder_id:
            raise ValueError("GOOGLE_DRIVE_FOLDER_ID not found in environment")
        
        # Initialize components
        self.embeddings = None
        self.vector_store = None
        self.qdrant_client = None
        self.google_loader = None
        
        logger.info(f"🔧 Configuration loaded:")
        logger.info(f"   📁 Google Drive Folder: {self.google_drive_folder_id}")
        logger.info(f"   🌐 Qdrant URL: {self.qdrant_url}")
        logger.info(f"   📊 Collection: {self.collection_name}")
        logger.info(f"   🤖 Embedding Model: {self.embedding_model}")
        logger.info(f"   ⏱️ Batch Size: {self.batch_size} (Rate limit optimized)")
    
    def initialize_components(self):
        """Initialize all required components"""
        try:
            # Initialize OpenAI embeddings with retry configuration
            self.embeddings = OpenAIEmbeddings(
                model=self.embedding_model,
                max_retries=self.max_retries,
                request_timeout=60
            )
            logger.info("✅ OpenAI embeddings initialized")
            
            # Initialize Qdrant client
            self.qdrant_client = QdrantClient(url=self.qdrant_url)
            logger.info("✅ Qdrant client initialized")
            
            # Check if collection exists, create if not
            self._ensure_collection_exists()
            
            # Initialize vector store
            self.vector_store = QdrantVectorStore.from_existing_collection(
                collection_name=self.collection_name,
                embedding=self.embeddings,
                url=self.qdrant_url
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
            
            # Show document details
            for i, doc in enumerate(documents):
                title = doc.metadata.get('title', 'Unknown')
                size = len(doc.page_content)
                logger.info(f"   📄 {i+1}. {title} ({size:,} characters)")
            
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
    
    def process_documents_to_chunks(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Process documents into chunks"""
        processed_chunks = []
        
        logger.info(f"🔄 Processing {len(documents)} documents into chunks...")
        
        # Initialize text splitter
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        
        for i, doc in enumerate(documents):
            try:
                title = doc['metadata'].get('title', 'Unknown')
                logger.info(f"📄 Processing document {i+1}/{len(documents)}: {title}")
                
                # Split the document
                texts = text_splitter.split_text(doc['content'])
                
                # Create chunks with metadata
                for chunk_idx, text in enumerate(texts):
                    chunk = {
                        "id": f"{doc['id']}_chunk_{chunk_idx}",
                        "content": text,
                        "metadata": {
                            **doc['metadata'],
                            "chunk_id": f"{doc['id']}_chunk_{chunk_idx}",
                            "chunk_index": chunk_idx,
                            "total_chunks": len(texts),
                            "source_document_id": doc['id'],
                            "chunk_size": len(text),
                            "processed_at": datetime.now().isoformat()
                        }
                    }
                    processed_chunks.append(chunk)
                
                logger.info(f"   ✅ Created {len(texts)} chunks")
                
            except Exception as e:
                logger.error(f"❌ Failed to process document {i+1}: {e}")
                continue
        
        logger.info(f"✅ Total processed chunks: {len(processed_chunks)}")
        return processed_chunks
    
    async def embed_and_store_chunks_with_retry(self, chunks: List[Dict[str, Any]]):
        """Embed and store chunks with rate limit handling"""
        logger.info(f"💾 Embedding and storing {len(chunks)} chunks with rate limit handling...")
        
        total_stored = 0
        failed_batches = []
        
        for i in range(0, len(chunks), self.batch_size):
            batch = chunks[i:i + self.batch_size]
            batch_num = i // self.batch_size + 1
            total_batches = (len(chunks) + self.batch_size - 1) // self.batch_size
            
            logger.info(f"📊 Processing batch {batch_num}/{total_batches} ({len(batch)} chunks)")
            
            success = False
            for attempt in range(self.max_retries):
                try:
                    # Prepare documents for vector store
                    documents = []
                    for chunk in batch:
                        doc = Document(
                            page_content=chunk['content'],
                            metadata=chunk['metadata']
                        )
                        documents.append(doc)
                    
                    # Add to vector store
                    self.vector_store.add_documents(documents)
                    total_stored += len(batch)
                    success = True
                    
                    logger.info(f"   ✅ Batch {batch_num} stored successfully (Total: {total_stored}/{len(chunks)})")
                    break
                    
                except Exception as e:
                    if "429" in str(e) or "rate" in str(e).lower():
                        wait_time = self.base_delay * (2 ** attempt)
                        logger.warning(f"   ⏳ Rate limit hit, waiting {wait_time}s before retry {attempt + 1}/{self.max_retries}")
                        await asyncio.sleep(wait_time)
                    else:
                        logger.error(f"   ❌ Batch {batch_num} failed: {e}")
                        break
            
            if not success:
                failed_batches.append(batch_num)
                logger.error(f"   ❌ Batch {batch_num} failed after {self.max_retries} attempts")
            
            # Wait between batches to avoid rate limits
            if i + self.batch_size < len(chunks):
                logger.info(f"   ⏳ Waiting {self.delay_between_batches}s before next batch...")
                await asyncio.sleep(self.delay_between_batches)
        
        if failed_batches:
            logger.warning(f"⚠️ Failed batches: {failed_batches}")
        
        logger.info(f"✅ Successfully stored {total_stored}/{len(chunks)} chunks in Qdrant")
        return total_stored
    
    async def index_documents(self):
        """Main indexing process with rate limit handling"""
        try:
            logger.info("🚀 Starting document indexing process with rate limit handling...")
            
            # Initialize all components
            logger.info("🔧 Initializing components...")
            self.initialize_components()
            
            # Load documents from Google Drive
            logger.info("📥 Loading documents from Google Drive...")
            documents = self.load_documents_from_google_drive()
            
            if not documents:
                logger.warning("⚠️ No documents found in Google Drive folder")
                return
            
            # Process documents into chunks
            logger.info("🔄 Processing documents into chunks...")
            chunks = self.process_documents_to_chunks(documents)
            
            if not chunks:
                logger.warning("⚠️ No chunks created from documents")
                return
            
            # Embed and store in Qdrant with retry logic
            logger.info("💾 Embedding and storing chunks with rate limit handling...")
            stored_count = await self.embed_and_store_chunks_with_retry(chunks)
            
            # Verify storage
            logger.info("🔍 Verifying document storage...")
            collection_info = self.qdrant_client.get_collection(self.collection_name)
            points_count = collection_info.points_count
            
            logger.info(f"✅ Indexing complete!")
            logger.info(f"   📊 Documents loaded: {len(documents)}")
            logger.info(f"   📄 Chunks created: {len(chunks)}")
            logger.info(f"   💾 Chunks stored: {stored_count}")
            logger.info(f"   🔢 Total points in collection: {points_count}")
            
            return {
                "documents_loaded": len(documents),
                "chunks_created": len(chunks),
                "chunks_stored": stored_count,
                "total_points": points_count
            }
            
        except Exception as e:
            logger.error(f"❌ Document indexing failed: {e}")
            raise

def main():
    """Main function"""
    try:
        # Create indexer
        indexer = RateLimitedDocumentIndexer()
        
        # Run indexing
        result = asyncio.run(indexer.index_documents())
        
        print("\n🎉 Document indexing completed successfully!")
        print(f"📊 Results: {result}")
        print("📍 You can now test queries that should return actual document sources.")
        print("🌐 Try the UI at: http://localhost:8000")
        print("\n🧪 Test these queries:")
        print("   - 'What is observability?'")
        print("   - 'Tell me about Ashnik'")
        print("   - 'What are the success stories?'")
        
    except KeyboardInterrupt:
        print("\n🛑 Indexing interrupted by user")
    except Exception as e:
        print(f"\n❌ Indexing failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()