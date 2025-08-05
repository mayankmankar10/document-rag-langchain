"""
Enhanced Vector Store Integration

This module provides enhanced vector database integration that works with the
chunking system and provides comprehensive embedding storage and retrieval.
"""

import sys
import os
import json
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, asdict
from datetime import datetime
import hashlib
import uuid

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
from qdrant_client.models import models

from pipeline.processing.enhanced_chunking import EnhancedChunker, ChunkMetadata
from pipeline.state_management.fingerprint_db import FingerprintDatabase
from pipeline.state_management.state_manager import StateManager


@dataclass
class EmbeddingMetadata:
    """Metadata for stored embeddings"""
    point_id: str
    chunk_id: str
    embedding_hash: str
    embedding_model: str
    embedding_dimensions: int
    created_at: str
    quality_score: float
    extraction_confidence: float
    
    def __post_init__(self):
        if not self.created_at:
            self.created_at = datetime.utcnow().isoformat()


class EnhancedVectorStore:
    """Enhanced vector store with chunking integration and metadata tracking"""
    
    def __init__(self,
                 fingerprint_db: FingerprintDatabase,
                 state_manager: StateManager,
                 collection_name: str = "documents",
                 embedding_model: str = "text-embedding-3-large",
                 qdrant_url: str = "http://localhost:6333",
                 qdrant_api_key: Optional[str] = None,
                 embedding_dimensions: int = 3072,
                 distance_metric: str = "cosine"):
        """
        Initialize enhanced vector store
        
        Args:
            fingerprint_db: Database for storing fingerprints
            state_manager: State manager for tracking processing
            collection_name: Name of the Qdrant collection
            embedding_model: OpenAI embedding model to use
            qdrant_url: Qdrant server URL
            qdrant_api_key: Qdrant API key
            embedding_dimensions: Embedding vector dimensions
            distance_metric: Distance metric for similarity search
        """
        self.fingerprint_db = fingerprint_db
        self.state_manager = state_manager
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.embedding_dimensions = embedding_dimensions
        self.distance_metric = distance_metric
        
        # Initialize OpenAI embeddings
        self.embeddings = OpenAIEmbeddings(model=embedding_model)
        
        # Initialize Qdrant client
        self.client = QdrantClient(
            url=qdrant_url,
            api_key=qdrant_api_key,
            timeout=120
        )
        
        # Initialize vector store
        self._init_vector_store()
        
        # Initialize embedding tracking
        self._init_embedding_tracking()
    
    def _init_vector_store(self):
        """Initialize Qdrant vector store"""
        # Create collection if it doesn't exist
        if not self.client.collection_exists(self.collection_name):
            distance_map = {
                "cosine": Distance.COSINE,
                "euclidean": Distance.EUCLID,
                "dot": Distance.DOT
            }
            
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.embedding_dimensions,
                    distance=distance_map.get(self.distance_metric, Distance.COSINE)
                )
            )
            print(f"Created Qdrant collection '{self.collection_name}' with {self.embedding_dimensions} dimensions")
        
        # Initialize LangChain vector store
        self.vector_store = QdrantVectorStore(
            client=self.client,
            collection_name=self.collection_name,
            embedding=self.embeddings
        )
    
    def _init_embedding_tracking(self):
        """Initialize embedding tracking table"""
        with self.fingerprint_db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS embeddings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                point_id TEXT UNIQUE NOT NULL,
                chunk_id TEXT NOT NULL,
                embedding_hash TEXT NOT NULL,
                embedding_model TEXT NOT NULL,
                embedding_dimensions INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                quality_score REAL,
                extraction_confidence REAL,
                FOREIGN KEY (chunk_id) REFERENCES chunks (chunk_id)
            )
        """)
            # Create indexes separately
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_embedding_point_id ON embeddings(point_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_embedding_chunk_id ON embeddings(chunk_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_embedding_hash ON embeddings(embedding_hash)")
            conn.commit()
    
    def _compute_embedding_hash(self, embedding: List[float]) -> str:
        """Compute hash for an embedding vector"""
        # Convert to bytes and hash
        embedding_bytes = b''.join(float(x).hex().encode() for x in embedding)
        return hashlib.sha256(embedding_bytes).hexdigest()
    
    def _generate_point_id(self, chunk_id: str) -> str:
        """
        Generates a unique and Qdrant-compatible ID for a chunk.
        Qdrant requires point IDs to be either a UUID or an unsigned integer.
        We will use a UUID.
        """
        # Create a UUID based on the hash of the chunk content for deterministic IDs
        # return hashlib.sha256(f"{chunk_id}_{timestamp}".encode()).hexdigest()
        return str(uuid.uuid4())
    
    def add_chunks(self, chunks_with_metadata: List[Tuple[Document, ChunkMetadata]]) -> Dict[str, Any]:
        """
        Add chunks to vector store with embeddings
        
        Args:
            chunks_with_metadata: List of (Document, ChunkMetadata) tuples
            
        Returns:
            Dictionary with operation results
        """
        if not chunks_with_metadata:
            return {"success": True, "processed": 0, "skipped": 0, "errors": []}
        
        results = {
            "success": True,
            "processed": 0,
            "skipped": 0,
            "errors": [],
            "point_ids": []
        }
        
        # Prepare points for batch insertion
        points = []
        embedding_metadata_list = []
        
        for chunk_doc, chunk_metadata in chunks_with_metadata:
            try:
                # Generate embedding
                embedding = self.embeddings.embed_documents([chunk_doc.page_content])[0]
                embedding_hash = self._compute_embedding_hash(embedding)
                
                # Check if embedding already exists
                with self.fingerprint_db.get_connection() as conn:
                    existing_embeddings = conn.execute(
                    "SELECT point_id FROM embeddings WHERE embedding_hash = ?",
                    (embedding_hash,)
                ).fetchall()
                
                if existing_embeddings:
                    results["skipped"] += 1
                    continue
                
                # Generate point ID
                point_id = self._generate_point_id(chunk_metadata.chunk_id)
                
                # Prepare metadata for Qdrant
                qdrant_metadata = {
                    "chunk_id": chunk_metadata.chunk_id,
                    "source_file_id": chunk_metadata.source_file_id,
                    "source_file_name": chunk_metadata.source_file_name,
                    "source_file_type": chunk_metadata.source_file_type,
                    "google_drive_url": chunk_metadata.google_drive_url,
                    "chunk_index": chunk_metadata.chunk_index,
                    "content_type": chunk_metadata.content_type,
                    "section_title": chunk_metadata.section_title,
                    "page_number": chunk_metadata.page_number,
                    "slide_number": chunk_metadata.slide_number,
                    "sheet_name": chunk_metadata.sheet_name,
                    "row_number": chunk_metadata.row_number,
                    "heading": chunk_metadata.heading,
                    "created_at": chunk_metadata.created_at,
                    "quality_score": chunk_metadata.quality_score,
                    "extraction_confidence": chunk_metadata.extraction_confidence,
                    "content": chunk_doc.page_content[:1000]  # Truncate for metadata
                }
                
                # Remove None values
                qdrant_metadata = {k: v for k, v in qdrant_metadata.items() if v is not None}
                
                # Create point
                point = PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload=qdrant_metadata
                )
                
                points.append(point)
                
                # Track embedding metadata
                embedding_metadata = EmbeddingMetadata(
                    point_id=point_id,
                    chunk_id=chunk_metadata.chunk_id,
                    embedding_hash=embedding_hash,
                    embedding_model=self.embedding_model,
                    embedding_dimensions=len(embedding),
                    created_at=chunk_metadata.created_at,
                    quality_score=chunk_metadata.quality_score or 0.0,
                    extraction_confidence=chunk_metadata.extraction_confidence or 0.0
                )
                
                embedding_metadata_list.append(embedding_metadata)
                results["point_ids"].append(point_id)
                
            except Exception as e:
                results["errors"].append(f"Error processing chunk {chunk_metadata.chunk_id}: {str(e)}")
                results["success"] = False
        
        # Batch insert points to Qdrant
        if points:
            try:
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=points
                )
                results["processed"] = len(points)
                
                # Store embedding metadata
                for embedding_metadata in embedding_metadata_list:
                    self._store_embedding_metadata(embedding_metadata)
                
                print(f"Successfully added {len(points)} chunks to vector store")
                
            except Exception as e:
                results["errors"].append(f"Error inserting points to Qdrant: {str(e)}")
                results["success"] = False
        
        return results
    
    def _store_embedding_metadata(self, embedding_metadata: EmbeddingMetadata):
        """Store embedding metadata in database"""
        try:
            with self.fingerprint_db.get_connection() as conn:
                conn.execute("""
                INSERT OR REPLACE INTO embeddings (
                    point_id, chunk_id, embedding_hash, embedding_model,
                    embedding_dimensions, created_at, quality_score, extraction_confidence
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                embedding_metadata.point_id,
                embedding_metadata.chunk_id,
                embedding_metadata.embedding_hash,
                embedding_metadata.embedding_model,
                embedding_metadata.embedding_dimensions,
                embedding_metadata.created_at,
                embedding_metadata.quality_score,
                embedding_metadata.extraction_confidence
            ))
        except Exception as e:
            print(f"Error storing embedding metadata: {e}")
            raise
    
    def search_similar(self, 
                      query: str,
                      limit: int = 5,
                      score_threshold: float = 0.0,
                      filter_conditions: Optional[Dict] = None) -> List[Dict[str, Any]]:
        """
        Search for similar chunks in the vector store
        
        Args:
            query: Search query text
            limit: Maximum number of results
            score_threshold: Minimum similarity score
            filter_conditions: Optional filter conditions
            
        Returns:
            List of search results with metadata
        """
        try:
            # Generate query embedding
            query_embedding = self.embeddings.embed_query(query)
            
            # Prepare filter
            search_filter = None
            if filter_conditions:
                conditions = []
                for field, value in filter_conditions.items():
                    conditions.append(FieldCondition(key=field, match=MatchValue(value=value)))
                search_filter = Filter(must=conditions)
            
            # Search in Qdrant
            search_results = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_embedding,
                limit=limit,
                score_threshold=score_threshold,
                query_filter=search_filter,
                with_payload=True
            )
            
            # Format results
            results = []
            for result in search_results:
                formatted_result = {
                    "score": result.score,
                    "chunk_id": result.payload.get("chunk_id"),
                    "content": result.payload.get("content"),
                    "source_file_name": result.payload.get("source_file_name"),
                    "source_file_type": result.payload.get("source_file_type"),
                    "google_drive_url": result.payload.get("google_drive_url"),
                    "section_title": result.payload.get("section_title"),
                    "page_number": result.payload.get("page_number"),
                    "slide_number": result.payload.get("slide_number"),
                    "sheet_name": result.payload.get("sheet_name"),
                    "heading": result.payload.get("heading"),
                    "quality_score": result.payload.get("quality_score"),
                    "extraction_confidence": result.payload.get("extraction_confidence"),
                    "created_at": result.payload.get("created_at")
                }
                results.append(formatted_result)
            
            return results
            
        except Exception as e:
            print(f"Error searching vector store: {e}")
            return []
    
    def search_by_file(self, file_id: str, limit: int = 10, query: str = None) -> List[Dict[str, Any]]:
        """Search for chunks from a specific file, optionally filtering by query string."""
        filter_conditions = {"source_file_id": file_id}
        try:
            scroll_result = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=Filter(must=[
                    FieldCondition(key="source_file_id", match=MatchValue(value=file_id))
                ]),
                limit=limit,
                with_payload=True
            )
            results = []
            for point in scroll_result[0]:
                content = point.payload.get("content", "")
                if query is not None:
                    if query.lower() not in content.lower():
                        continue
                formatted_result = {
                    "point_id": point.id,
                    "chunk_id": point.payload.get("chunk_id"),
                    "content": content,
                    "source_file_name": point.payload.get("source_file_name"),
                    "section_title": point.payload.get("section_title"),
                    "page_number": point.payload.get("page_number"),
                    "quality_score": point.payload.get("quality_score"),
                    "created_at": point.payload.get("created_at")
                }
                results.append(formatted_result)
                if len(results) >= limit:
                    break
            return results
        except Exception as e:
            print(f"Error searching by file: {e}")
            return []
    
    def get_embedding_statistics(self) -> Dict[str, Any]:
        """Get statistics about stored embeddings"""
        try:
            with self.fingerprint_db.get_connection() as conn:
                cursor = conn.execute("""
                SELECT 
                    COUNT(*) as total_embeddings,
                    AVG(quality_score) as avg_quality_score,
                    AVG(extraction_confidence) as avg_extraction_confidence,
                    embedding_model,
                    COUNT(*) as model_count
                FROM embeddings
                GROUP BY embedding_model
            """)
            
            stats = {
                "total_embeddings": 0,
                "avg_quality_score": 0,
                "avg_extraction_confidence": 0,
                "by_model": {}
            }
            
            for row in cursor.fetchall():
                if stats["total_embeddings"] == 0:  # First row
                    stats["total_embeddings"] = row[0]
                    stats["avg_quality_score"] = row[1]
                    stats["avg_extraction_confidence"] = row[2]
                
                stats["by_model"][row[3]] = row[4]
            
            # Get Qdrant collection info
            try:
                collection_info = self.client.get_collection(self.collection_name)
                stats["qdrant_collection"] = {
                    "points_count": collection_info.points_count,
                    "vectors_count": collection_info.vectors_count,
                    "status": collection_info.status
                }
            except Exception as e:
                stats["qdrant_collection"] = {"error": str(e)}
            
            return stats
            
        except Exception as e:
            print(f"Error getting embedding statistics: {e}")
            return {}
    
    def delete_file_embeddings(self, file_id: str) -> int:
        """Delete all embeddings for a specific file"""
        try:
            # Get point IDs for the file
            point_ids = []
            try:
                with self.fingerprint_db.get_connection() as conn:
                    cursor = conn.execute("""
                    SELECT e.point_id FROM embeddings e
                    JOIN chunks c ON e.chunk_id = c.chunk_id
                    WHERE c.source_file_id = ?
                """, (file_id,))
                    
                    # Fetch all rows before the connection closes
                    rows = cursor.fetchall()
                    point_ids = [row[0] for row in rows]
            except Exception as e:
                print(f"Warning: Could not query embeddings for file {file_id}: {e}")
                return 0
            
            if not point_ids:
                print(f"No embeddings found for file {file_id}")
                return 0
            
            # Delete from Qdrant
            try:
                self.client.delete(
                    collection_name=self.collection_name,
                    points_selector=models.PointIdsList(points=point_ids)
                )
                print(f"Deleted {len(point_ids)} embeddings from Qdrant for file {file_id}")
            except Exception as e:
                print(f"Warning: Could not delete embeddings from Qdrant for file {file_id}: {e}")
            
            # Delete from local database
            deleted_count = 0
            try:
                with self.fingerprint_db.get_connection() as conn:
                    deleted_count = conn.execute("""
                    DELETE FROM embeddings 
                    WHERE point_id IN ({})
                """.format(','.join('?' * len(point_ids))), point_ids).rowcount
                    conn.commit()
            except Exception as e:
                print(f"Warning: Could not delete embeddings from database for file {file_id}: {e}")
            
            print(f"Deleted {deleted_count} embeddings for file {file_id}")
            return deleted_count
            
        except Exception as e:
            print(f"Error deleting file embeddings: {e}")
            return 0
    
    def cleanup_orphaned_embeddings(self) -> int:
        """Clean up embeddings for chunks that no longer exist"""
        try:
            # Get orphaned point IDs
            with self.fingerprint_db.get_connection() as conn:
                cursor = conn.execute("""
                SELECT point_id FROM embeddings
                WHERE chunk_id NOT IN (
                    SELECT chunk_id FROM chunks
                )
            """)
            
            point_ids = [row[0] for row in cursor.fetchall()]
            
            if not point_ids:
                return 0
            
            # Delete from Qdrant
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.PointIdsList(points=point_ids)
            )
            
            # Delete from local database
            with self.fingerprint_db.get_connection() as conn:
                deleted_count = conn.execute("""
                DELETE FROM embeddings 
                WHERE point_id IN ({})
            """.format(','.join('?' * len(point_ids))), point_ids).rowcount
            
            print(f"Cleaned up {deleted_count} orphaned embeddings")
            return deleted_count
            
        except Exception as e:
            print(f"Error cleaning up orphaned embeddings: {e}")
            return 0
    
    def rebuild_collection(self) -> Dict[str, Any]:
        """Rebuild the Qdrant collection from scratch"""
        try:
            # Delete existing collection
            if self.client.collection_exists(self.collection_name):
                self.client.delete_collection(self.collection_name)
            
            # Recreate collection
            self._init_vector_store()
            
            # Clear embedding tracking
            with self.fingerprint_db.get_connection() as conn:
                conn.execute("DELETE FROM embeddings")
            
            return {
                "success": True,
                "message": f"Collection '{self.collection_name}' rebuilt successfully"
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }


class VectorStoreAPI:
    """API wrapper for vector store operations"""
    
    def __init__(self, vector_store: EnhancedVectorStore):
        self.vector_store = vector_store
    
    def add_documents(self, documents: List[Document], file_id: str) -> Dict[str, Any]:
        """API endpoint for adding documents"""
        try:
            # This would typically integrate with the chunking pipeline
            # For now, return a placeholder response
            return {
                "success": True,
                "message": "Documents added successfully",
                "file_id": file_id,
                "document_count": len(documents)
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }
    
    def search(self, query: str, limit: int = 5, filters: Optional[Dict] = None) -> Dict[str, Any]:
        """API endpoint for searching documents"""
        try:
            results = self.vector_store.search_similar(
                query=query,
                limit=limit,
                filter_conditions=filters
            )
            
            return {
                "success": True,
                "query": query,
                "results": results,
                "total_results": len(results)
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }
    
    def get_file_chunks(self, file_id: str) -> Dict[str, Any]:
        """API endpoint for getting chunks from a specific file"""
        try:
            results = self.vector_store.search_by_file(file_id)
            
            return {
                "success": True,
                "file_id": file_id,
                "chunks": results,
                "total_chunks": len(results)
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }
    
    def get_statistics(self) -> Dict[str, Any]:
        """API endpoint for getting vector store statistics"""
        try:
            stats = self.vector_store.get_embedding_statistics()
            
            return {
                "success": True,
                "statistics": stats
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }


if __name__ == "__main__":
    # Test the enhanced vector store
    from pipeline.state_management.fingerprint_db import FingerprintDatabase
    from pipeline.state_management.state_manager import StateManager
    from pipeline.processing.enhanced_chunking import EnhancedChunker
    
    # Initialize components
    fingerprint_db = FingerprintDatabase()
    state_manager = StateManager(fingerprint_db)
    
    # Create vector store
    vector_store = EnhancedVectorStore(
        fingerprint_db=fingerprint_db,
        state_manager=state_manager,
        collection_name="test_collection"
    )
    
    # Test with sample data
    sample_doc = Document(
        page_content="This is a test document for vector storage.",
        metadata={
            'file_id': 'test_file_1',
            'file_name': 'test.txt',
            'file_type': 'text',
            'google_drive_url': 'https://drive.google.com/file/d/test'
        }
    )
    
    # Create chunker and process
    chunker = EnhancedChunker(
        fingerprint_db=fingerprint_db,
        state_manager=state_manager
    )
    
    chunks = chunker.chunk_documents([sample_doc], 'test_file_1')
    
    # Add to vector store
    result = vector_store.add_chunks(chunks)
    print("Add result:", result)
    
    # Search
    search_results = vector_store.search_similar("test document")
    print("Search results:", search_results)
    
    # Get statistics
    stats = vector_store.get_embedding_statistics()
    print("Statistics:", stats) 