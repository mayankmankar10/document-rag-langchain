"""
Enhanced Chunking and Deduplication System

This module provides advanced chunking capabilities that build on the existing recursive_splitter.py
with added features for deduplication, metadata storage, and integration with the fingerprinting system.
Now includes advanced text preprocessing and optimized chunking strategies.
"""

import sys
import os
import hashlib
import json
from typing import List, Dict, Set, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime
from collections import defaultdict

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from text_splitting.recursive_splitter import split_documents
from pipeline.state_management.fingerprint_db import FingerprintDatabase
from pipeline.state_management.state_manager import StateManager
from pipeline.processing.text_preprocessor import create_preprocessor, create_chunking_optimizer, PreprocessingConfig


@dataclass
class ChunkMetadata:
    """Metadata for a document chunk"""
    chunk_id: str
    chunk_hash: str
    source_file_id: str
    source_file_name: str
    source_file_type: str
    google_drive_url: str
    chunk_index: int
    chunk_size: int
    chunk_overlap: int
    content_type: str
    section_title: Optional[str] = None
    page_number: Optional[int] = None
    slide_number: Optional[int] = None
    sheet_name: Optional[str] = None
    row_number: Optional[int] = None
    column_headers: Optional[List[str]] = None
    heading: Optional[str] = None
    created_at: str = None
    embedding_model: Optional[str] = None
    embedding_dimensions: Optional[int] = None
    quality_score: Optional[float] = None
    extraction_confidence: Optional[float] = None
    text_quality_score: Optional[float] = None
    detected_language: Optional[str] = None
    sentence_count: Optional[int] = None
    paragraph_count: Optional[int] = None
    chunk_type: Optional[str] = None
    extracted_keywords: Optional[List[str]] = None
    
    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.utcnow().isoformat()


class EnhancedChunker:
    """Enhanced chunking system with deduplication, metadata storage, and advanced preprocessing"""
    
    def __init__(self, 
                 fingerprint_db: FingerprintDatabase,
                 state_manager: StateManager,
                 chunk_size: int = 1500,
                 chunk_overlap: int = 300,
                 min_chunk_size: int = 100,
                 max_chunk_size: int = 3000,
                 embedding_model: str = "text-embedding-3-large",
                 embedding_dimensions: int = 3072):
        """
        Initialize the enhanced chunker
        
        Args:
            fingerprint_db: Database for storing fingerprints
            state_manager: State manager for tracking processing
            chunk_size: Default chunk size (increased for better context)
            chunk_overlap: Overlap between chunks (increased for better continuity)
            min_chunk_size: Minimum chunk size
            max_chunk_size: Maximum chunk size
            embedding_model: Name of embedding model
            embedding_dimensions: Embedding dimensions
        """
        self.fingerprint_db = fingerprint_db
        self.state_manager = state_manager
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self.embedding_model = embedding_model
        self.embedding_dimensions = embedding_dimensions
        
        # Initialize text preprocessor with optimized configuration
        self.preprocessing_config = PreprocessingConfig(
            fix_pdf_artifacts=True,
            reconstruct_paragraphs=True,
            remove_page_numbers=True,
            fix_table_text=True,
            normalize_whitespace=True,
            fix_line_breaks=True,
            remove_orphaned_chars=True,
            min_sentence_length=15,
            min_chunk_length=100
        )
        self.preprocessor = create_preprocessor(self.preprocessing_config)
        
        # Initialize chunking optimizer
        self.chunking_optimizer = create_chunking_optimizer(self.preprocessing_config)
        
        # Initialize chunk storage
        self._init_chunk_storage()
        
        # Cache for duplicate detection
        self._chunk_hashes: Set[str] = set()
        self._load_existing_chunk_hashes()
    
    def _init_chunk_storage(self):
        """Initialize chunk storage table"""
        try:
            # Create chunks table if it doesn't exist
            with self.fingerprint_db.get_connection() as conn:
                cursor = conn.cursor()
                
                # Drop existing table to recreate with correct schema
                try:
                    cursor.execute("DROP TABLE IF EXISTS chunks")
                except Exception:
                    pass
                
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS chunks (
                        chunk_id TEXT PRIMARY KEY,
                        chunk_hash TEXT UNIQUE,
                        source_file_id TEXT,
                        source_file_name TEXT,
                        source_file_type TEXT,
                        google_drive_url TEXT,
                        chunk_index INTEGER,
                        chunk_size INTEGER,
                        chunk_overlap INTEGER,
                        content_type TEXT,
                        section_title TEXT,
                        page_number INTEGER,
                        slide_number INTEGER,
                        sheet_name TEXT,
                        row_number INTEGER,
                        column_headers TEXT,
                        heading TEXT,
                        created_at TEXT,
                        embedding_model TEXT,
                        embedding_dimensions INTEGER,
                        quality_score REAL,
                        extraction_confidence REAL,
                        text_quality_score REAL,
                        detected_language TEXT,
                        sentence_count INTEGER,
                        paragraph_count INTEGER,
                        chunk_type TEXT,
                        extracted_keywords TEXT,
                        chunk_content TEXT,
                        content TEXT,
                        created_at_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """)
                
                # Add content column if it doesn't exist
                try:
                    cursor.execute("ALTER TABLE chunks ADD COLUMN content TEXT")
                except Exception:
                    # Column already exists
                    pass
                
                conn.commit()
                
        except Exception as e:
            print(f"Error initializing chunk storage: {e}")
    
    def _load_existing_chunk_hashes(self):
        """Load existing chunk hashes from database"""
        try:
            with self.fingerprint_db.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT chunk_hash FROM chunks")
                self._chunk_hashes = {row[0] for row in cursor.fetchall()}
        except Exception as e:
            print(f"Error loading existing chunk hashes: {e}")
            self._chunk_hashes = set()
    
    def _compute_chunk_hash(self, content: str, metadata: Dict) -> str:
        """Compute hash for chunk content and metadata"""
        # Create a unique identifier based on content and key metadata
        hash_input = f"{content}_{metadata.get('source_file_id', '')}_{metadata.get('chunk_index', 0)}"
        return hashlib.sha256(hash_input.encode()).hexdigest()
    
    def _generate_chunk_id(self, file_id: str, chunk_index: int) -> str:
        """Generate unique chunk ID"""
        return f"{file_id}_chunk_{chunk_index:04d}"
    
    def _calculate_quality_score(self, content: str, metadata: Dict) -> float:
        """Calculate quality score for chunk"""
        # Use text quality score from preprocessing if available
        text_quality = metadata.get("text_quality_score", 0.0)
        
        # Additional quality factors
        content_length = len(content)
        if content_length < self.min_chunk_size:
            return 0.0
        
        # Length factor (prefer chunks in optimal range)
        length_factor = 1.0
        if content_length < self.chunk_size * 0.5:
            length_factor = 0.8
        elif content_length > self.max_chunk_size:
            length_factor = 0.9
        
        # Sentence structure factor
        sentence_count = metadata.get("sentence_count", 1)
        sentence_factor = min(1.0, sentence_count / 3.0)  # Prefer chunks with multiple sentences
        
        # Language detection factor
        language_factor = 1.0 if metadata.get("detected_language") == "en" else 0.8
        
        # Combine factors
        quality_score = (text_quality * 0.4 + 
                        length_factor * 0.2 + 
                        sentence_factor * 0.2 + 
                        language_factor * 0.2)
        
        return min(1.0, max(0.0, quality_score))
    
    def chunk_documents(self, documents: List[Document], file_id: str) -> List[Tuple[Document, ChunkMetadata]]:
        """
        Chunk documents using advanced preprocessing and optimized strategies
        
        Args:
            documents: List of documents to chunk
            file_id: Source file ID
            
        Returns:
            List of tuples containing (Document, ChunkMetadata)
        """
        if not documents:
            return []
        
        # Preprocess all documents
        processed_docs = self.preprocessor.preprocess_documents(documents)
        
        # Filter out very low quality documents
        processed_docs = [doc for doc in processed_docs 
                         if doc.metadata.get("text_quality_score", 0.0) >= 0.3]
        
        if not processed_docs:
            return []
        
        # Group documents by file type for optimized chunking
        file_type = processed_docs[0].metadata.get("file_type", "unknown")
        
        if file_type == "pdf":
            return self._chunk_pdf_documents(processed_docs, file_id)
        elif file_type == "docx":
            return self._chunk_docx_documents(processed_docs, file_id)
        elif file_type == "pptx":
            return self._chunk_pptx_documents(processed_docs, file_id)
        elif file_type == "excel":
            return self._chunk_excel_documents(processed_docs, file_id)
        else:
            return self._chunk_generic_documents(processed_docs, file_id)
    
    def _chunk_pdf_documents(self, documents: List[Document], file_id: str) -> List[Tuple[Document, ChunkMetadata]]:
        """Chunk PDF documents using semantic chunking"""
        chunks = []
        chunk_index = 0
        
        for doc in documents:
            # Use semantic chunking for PDFs
            semantic_chunks = self.chunking_optimizer.create_semantic_chunks(
                doc.page_content, self.chunk_size, self.chunk_overlap
            )
            
            for chunk_content in semantic_chunks:
                # Create chunk document
                chunk_doc = Document(
                    page_content=chunk_content,
                    metadata=doc.metadata.copy()
                )
                
                # Create chunk metadata
                chunk_metadata = ChunkMetadata(
                    chunk_id=self._generate_chunk_id(file_id, chunk_index),
                    chunk_hash=self._compute_chunk_hash(chunk_content, doc.metadata),
                    source_file_id=file_id,
                    source_file_name=doc.metadata.get("file_name", "unknown"),
                    source_file_type=doc.metadata.get("file_type", "pdf"),
                    google_drive_url=doc.metadata.get("google_drive_url", ""),
                    chunk_index=chunk_index,
                    chunk_size=len(chunk_content),
                    chunk_overlap=self.chunk_overlap,
                    content_type=doc.metadata.get("content_type", "text"),
                    section_title=doc.metadata.get("section_title"),
                    page_number=doc.metadata.get("page_number"),
                    heading=doc.metadata.get("heading"),
                    embedding_model=self.embedding_model,
                    embedding_dimensions=self.embedding_dimensions,
                    quality_score=self._calculate_quality_score(chunk_content, doc.metadata),
                    text_quality_score=doc.metadata.get("text_quality_score"),
                    detected_language=doc.metadata.get("detected_language"),
                    sentence_count=len(chunk_content.split('.')),
                    chunk_type="semantic",
                    extracted_keywords=doc.metadata.get("extracted_keywords")
                )
                
                # Check for duplicates
                if chunk_metadata.chunk_hash not in self._chunk_hashes:
                    chunks.append((chunk_doc, chunk_metadata))
                    self._chunk_hashes.add(chunk_metadata.chunk_hash)
                    chunk_index += 1
        
        return chunks
    
    def _chunk_docx_documents(self, documents: List[Document], file_id: str) -> List[Tuple[Document, ChunkMetadata]]:
        """Chunk DOCX documents using paragraph-based chunking"""
        chunks = []
        chunk_index = 0
        
        for doc in documents:
            # Use paragraph chunking for DOCX
            paragraph_chunks = self.chunking_optimizer.create_paragraph_chunks(
                doc.page_content, self.chunk_size, self.chunk_overlap
            )
            
            for chunk_content in paragraph_chunks:
                # Create chunk document
                chunk_doc = Document(
                    page_content=chunk_content,
                    metadata=doc.metadata.copy()
                )
                
                # Create chunk metadata
                chunk_metadata = ChunkMetadata(
                    chunk_id=self._generate_chunk_id(file_id, chunk_index),
                    chunk_hash=self._compute_chunk_hash(chunk_content, doc.metadata),
                    source_file_id=file_id,
                    source_file_name=doc.metadata.get("file_name", "unknown"),
                    source_file_type=doc.metadata.get("file_type", "docx"),
                    google_drive_url=doc.metadata.get("google_drive_url", ""),
                    chunk_index=chunk_index,
                    chunk_size=len(chunk_content),
                    chunk_overlap=self.chunk_overlap,
                    content_type=doc.metadata.get("content_type", "text"),
                    section_title=doc.metadata.get("section_title"),
                    heading=doc.metadata.get("heading"),
                    embedding_model=self.embedding_model,
                    embedding_dimensions=self.embedding_dimensions,
                    quality_score=self._calculate_quality_score(chunk_content, doc.metadata),
                    text_quality_score=doc.metadata.get("text_quality_score"),
                    detected_language=doc.metadata.get("detected_language"),
                    paragraph_count=len(chunk_content.split('\n\n')),
                    chunk_type="paragraph",
                    extracted_keywords=doc.metadata.get("extracted_keywords")
                )
                
                # Check for duplicates
                if chunk_metadata.chunk_hash not in self._chunk_hashes:
                    chunks.append((chunk_doc, chunk_metadata))
                    self._chunk_hashes.add(chunk_metadata.chunk_hash)
                    chunk_index += 1
        
        return chunks
    
    def _chunk_pptx_documents(self, documents: List[Document], file_id: str) -> List[Tuple[Document, ChunkMetadata]]:
        """Chunk PPTX documents (keep slides as single chunks)"""
        chunks = []
        chunk_index = 0
        
        for doc in documents:
            # For PPTX, keep each slide as a single chunk
            content = doc.page_content.strip()
            if len(content) < self.min_chunk_size:
                continue
            
            # Create chunk document
            chunk_doc = Document(
                page_content=content,
                metadata=doc.metadata
            )
            
            # Create chunk metadata
            chunk_metadata = ChunkMetadata(
                chunk_id=self._generate_chunk_id(file_id, chunk_index),
                chunk_hash=self._compute_chunk_hash(content, doc.metadata),
                source_file_id=file_id,
                source_file_name=doc.metadata.get("file_name", "unknown"),
                source_file_type=doc.metadata.get("file_type", "pptx"),
                google_drive_url=doc.metadata.get("google_drive_url", ""),
                chunk_index=chunk_index,
                chunk_size=len(content),
                chunk_overlap=0,  # No overlap for slides
                content_type=doc.metadata.get("content_type", "slide_content"),
                slide_number=doc.metadata.get("slide_number"),
                heading=doc.metadata.get("slide_title"),
                embedding_model=self.embedding_model,
                embedding_dimensions=self.embedding_dimensions,
                quality_score=self._calculate_quality_score(content, doc.metadata),
                text_quality_score=doc.metadata.get("text_quality_score"),
                detected_language=doc.metadata.get("detected_language"),
                chunk_type="slide",
                extracted_keywords=doc.metadata.get("extracted_keywords")
            )
            
            # Check for duplicates
            if chunk_metadata.chunk_hash not in self._chunk_hashes:
                chunks.append((chunk_doc, chunk_metadata))
                self._chunk_hashes.add(chunk_metadata.chunk_hash)
                chunk_index += 1
        
        return chunks
    
    def _chunk_excel_documents(self, documents: List[Document], file_id: str) -> List[Tuple[Document, ChunkMetadata]]:
        """Chunk Excel documents (keep rows as single chunks)"""
        chunks = []
        chunk_index = 0
        
        for doc in documents:
            # For Excel, keep each row as a single chunk
            content = doc.page_content.strip()
            if len(content) < self.min_chunk_size:
                continue
            
            # Create chunk document
            chunk_doc = Document(
                page_content=content,
                metadata=doc.metadata
            )
            
            # Create chunk metadata
            chunk_metadata = ChunkMetadata(
                chunk_id=self._generate_chunk_id(file_id, chunk_index),
                chunk_hash=self._compute_chunk_hash(content, doc.metadata),
                source_file_id=file_id,
                source_file_name=doc.metadata.get("file_name", "unknown"),
                source_file_type=doc.metadata.get("file_type", "excel"),
                google_drive_url=doc.metadata.get("google_drive_url", ""),
                chunk_index=chunk_index,
                chunk_size=len(content),
                chunk_overlap=0,  # No overlap for rows
                content_type=doc.metadata.get("content_type", "row"),
                sheet_name=doc.metadata.get("sheet_name"),
                row_number=doc.metadata.get("row_number"),
                column_headers=doc.metadata.get("column_headers"),
                embedding_model=self.embedding_model,
                embedding_dimensions=self.embedding_dimensions,
                quality_score=self._calculate_quality_score(content, doc.metadata),
                text_quality_score=doc.metadata.get("text_quality_score"),
                detected_language=doc.metadata.get("detected_language"),
                chunk_type="row",
                extracted_keywords=doc.metadata.get("extracted_keywords")
            )
            
            # Check for duplicates
            if chunk_metadata.chunk_hash not in self._chunk_hashes:
                chunks.append((chunk_doc, chunk_metadata))
                self._chunk_hashes.add(chunk_metadata.chunk_hash)
                chunk_index += 1
        
        return chunks
    
    def _chunk_generic_documents(self, documents: List[Document], file_id: str) -> List[Tuple[Document, ChunkMetadata]]:
        """Chunk generic documents using recursive text splitting"""
        chunks = []
        chunk_index = 0
        
        for doc in documents:
            # Use recursive text splitting for generic documents
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                length_function=len,
                separators=["\n\n", "\n", ". ", " ", ""]
            )
            
            split_chunks = splitter.split_text(doc.page_content)
            
            for i, chunk_content in enumerate(split_chunks):
                if len(chunk_content.strip()) < self.min_chunk_size:
                    continue
                
                # Create chunk document
                chunk_doc = Document(
                    page_content=chunk_content,
                    metadata=doc.metadata
                )
                
                # Create chunk metadata
                chunk_metadata = ChunkMetadata(
                    chunk_id=self._generate_chunk_id(file_id, chunk_index),
                    chunk_hash=self._compute_chunk_hash(chunk_content, doc.metadata),
                    source_file_id=file_id,
                    source_file_name=doc.metadata.get("file_name", "unknown"),
                    source_file_type=doc.metadata.get("file_type", "unknown"),
                    google_drive_url=doc.metadata.get("google_drive_url", ""),
                    chunk_index=chunk_index,
                    chunk_size=len(chunk_content),
                    chunk_overlap=self.chunk_overlap,
                    content_type=doc.metadata.get("content_type", "text"),
                    embedding_model=self.embedding_model,
                    embedding_dimensions=self.embedding_dimensions,
                    quality_score=self._calculate_quality_score(chunk_content, doc.metadata),
                    text_quality_score=doc.metadata.get("text_quality_score"),
                    detected_language=doc.metadata.get("detected_language"),
                    chunk_type="recursive",
                    extracted_keywords=doc.metadata.get("extracted_keywords")
                )
                
                # Check for duplicates
                if chunk_metadata.chunk_hash not in self._chunk_hashes:
                    chunks.append((chunk_doc, chunk_metadata))
                    self._chunk_hashes.add(chunk_metadata.chunk_hash)
                    chunk_index += 1
        
        return chunks
    
    def store_chunk_metadata(self, chunk_metadata: ChunkMetadata, chunk_content: str):
        """Store chunk metadata and content in database"""
        try:
            # Convert metadata to dict
            metadata_dict = asdict(chunk_metadata)
            
            # Handle list fields
            if metadata_dict.get("column_headers"):
                metadata_dict["column_headers"] = json.dumps(metadata_dict["column_headers"])
            if metadata_dict.get("extracted_keywords"):
                metadata_dict["extracted_keywords"] = json.dumps(metadata_dict["extracted_keywords"])
            
            # Insert into database
            with self.fingerprint_db.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT OR REPLACE INTO chunks (
                        chunk_id, chunk_hash, source_file_id, source_file_name, source_file_type,
                        google_drive_url, chunk_index, chunk_size, chunk_overlap, content_type,
                        section_title, page_number, slide_number, sheet_name, row_number,
                        column_headers, heading, created_at, embedding_model, embedding_dimensions,
                        quality_score, extraction_confidence, text_quality_score, detected_language,
                        sentence_count, paragraph_count, chunk_type, extracted_keywords, chunk_content
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    metadata_dict["chunk_id"], metadata_dict["chunk_hash"], metadata_dict["source_file_id"],
                    metadata_dict["source_file_name"], metadata_dict["source_file_type"], metadata_dict["google_drive_url"],
                    metadata_dict["chunk_index"], metadata_dict["chunk_size"], metadata_dict["chunk_overlap"],
                    metadata_dict["content_type"], metadata_dict["section_title"], metadata_dict["page_number"],
                    metadata_dict["slide_number"], metadata_dict["sheet_name"], metadata_dict["row_number"],
                    metadata_dict["column_headers"], metadata_dict["heading"], metadata_dict["created_at"],
                    metadata_dict["embedding_model"], metadata_dict["embedding_dimensions"], metadata_dict["quality_score"],
                    metadata_dict["extraction_confidence"], metadata_dict["text_quality_score"], metadata_dict["detected_language"],
                    metadata_dict["sentence_count"], metadata_dict["paragraph_count"], metadata_dict["chunk_type"],
                    metadata_dict["extracted_keywords"], chunk_content
                ))
                conn.commit()
            
        except Exception as e:
            print(f"Error storing chunk metadata: {e}")
            # Use proper database connection for rollback
            try:
                with self.fingerprint_db.get_connection() as conn:
                    conn.rollback()
            except Exception as rollback_error:
                print(f"Error during rollback: {rollback_error}")
    
    def get_chunk_metadata(self, chunk_id: str) -> Optional[ChunkMetadata]:
        """Retrieve chunk metadata from database"""
        try:
            with self.fingerprint_db.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT * FROM chunks WHERE chunk_id = ?
                """, (chunk_id,))
                
                row = cursor.fetchone()
                if row:
                    # Convert row to ChunkMetadata
                    metadata = ChunkMetadata(
                        chunk_id=row[0], chunk_hash=row[1], source_file_id=row[2],
                        source_file_name=row[3], source_file_type=row[4], google_drive_url=row[5],
                        chunk_index=row[6], chunk_size=row[7], chunk_overlap=row[8],
                        content_type=row[9], section_title=row[10], page_number=row[11],
                        slide_number=row[12], sheet_name=row[13], row_number=row[14],
                        column_headers=json.loads(row[15]) if row[15] else None,
                        heading=row[16], created_at=row[17], embedding_model=row[18],
                        embedding_dimensions=row[19], quality_score=row[20], extraction_confidence=row[21],
                        text_quality_score=row[22], detected_language=row[23], sentence_count=row[24],
                        paragraph_count=row[25], chunk_type=row[26],
                        extracted_keywords=json.loads(row[27]) if row[27] else None
                    )
                    return metadata
                
                return None
            
        except Exception as e:
            print(f"Error retrieving chunk metadata: {e}")
            return None
    
    def get_file_chunks(self, file_id: str) -> List[ChunkMetadata]:
        """Get all chunks for a specific file"""
        try:
            with self.fingerprint_db.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT * FROM chunks WHERE source_file_id = ? ORDER BY chunk_index
                """, (file_id,))
                
                chunks = []
                for row in cursor.fetchall():
                    metadata = ChunkMetadata(
                        chunk_id=row[0], chunk_hash=row[1], source_file_id=row[2],
                        source_file_name=row[3], source_file_type=row[4], google_drive_url=row[5],
                        chunk_index=row[6], chunk_size=row[7], chunk_overlap=row[8],
                        content_type=row[9], section_title=row[10], page_number=row[11],
                        slide_number=row[12], sheet_name=row[13], row_number=row[14],
                        column_headers=json.loads(row[15]) if row[15] else None,
                        heading=row[16], created_at=row[17], embedding_model=row[18],
                        embedding_dimensions=row[19], quality_score=row[20], extraction_confidence=row[21],
                        text_quality_score=row[22], detected_language=row[23], sentence_count=row[24],
                        paragraph_count=row[25], chunk_type=row[26],
                        extracted_keywords=json.loads(row[27]) if row[27] else None
                    )
                    chunks.append(metadata)
                
                return chunks
            
        except Exception as e:
            print(f"Error retrieving file chunks: {e}")
            return []
    
    def get_chunk_statistics(self) -> Dict:
        """Get statistics about stored chunks"""
        try:
            with self.fingerprint_db.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT 
                        COUNT(*) as total_chunks,
                        COUNT(DISTINCT source_file_id) as unique_files,
                        AVG(chunk_size) as avg_chunk_size,
                        AVG(quality_score) as avg_quality_score,
                        source_file_type,
                        COUNT(*) as count
                    FROM chunks 
                    GROUP BY source_file_type
                """)
                
                stats = {
                    "total_chunks": 0,
                    "unique_files": 0,
                    "avg_chunk_size": 0,
                    "avg_quality_score": 0,
                    "by_type": {}
                }
                
                for row in cursor.fetchall():
                    if row[4]:  # source_file_type
                        stats["by_type"][row[4]] = row[5]
                    else:
                        stats["total_chunks"] = row[0]
                        stats["unique_files"] = row[1]
                        stats["avg_chunk_size"] = row[2] or 0
                        stats["avg_quality_score"] = row[3] or 0
                
                return stats
            
        except Exception as e:
            print(f"Error retrieving chunk statistics: {e}")
            return {}
    
    def cleanup_orphaned_chunks(self):
        """Remove chunks for files that no longer exist"""
        try:
            with self.fingerprint_db.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    DELETE FROM chunks 
                    WHERE source_file_id NOT IN (SELECT file_id FROM files)
                """)
                conn.commit()
        except Exception as e:
            print(f"Error cleaning up orphaned chunks: {e}")
    
    def delete_file_chunks(self, file_id: str) -> int:
        """Delete all chunks for a specific file"""
        try:
            with self.fingerprint_db.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    DELETE FROM chunks WHERE source_file_id = ?
                """, (file_id,))
                
                deleted_count = cursor.rowcount
                conn.commit()
                
                # Remove from hash cache
                chunks_to_remove = [chunk_id for chunk_id in self._chunk_hashes 
                                  if chunk_id.startswith(file_id)]
                for chunk_id in chunks_to_remove:
                    self._chunk_hashes.discard(chunk_id)
                
                return deleted_count
            
        except Exception as e:
            print(f"Error deleting file chunks: {e}")
            return 0


class ChunkDeduplicator:
    """Advanced chunk deduplication using semantic similarity"""
    
    def __init__(self, similarity_threshold: float = 0.9):
        self.similarity_threshold = similarity_threshold
    
    def _calculate_similarity(self, content1: str, content2: str) -> float:
        """Calculate similarity between two chunks"""
        # Simple Jaccard similarity for now
        # In production, use more sophisticated methods like cosine similarity with embeddings
        words1 = set(content1.lower().split())
        words2 = set(content2.lower().split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        return len(intersection) / len(union)
    
    def find_similar_chunks(self, chunks: List[Tuple[Document, ChunkMetadata]]) -> List[List[int]]:
        """Find groups of similar chunks"""
        similar_groups = []
        processed = set()
        
        for i, (doc1, meta1) in enumerate(chunks):
            if i in processed:
                continue
            
            similar_indices = [i]
            processed.add(i)
            
            for j, (doc2, meta2) in enumerate(chunks[i+1:], i+1):
                if j in processed:
                    continue
                
                similarity = self._calculate_similarity(doc1.page_content, doc2.page_content)
                if similarity >= self.similarity_threshold:
                    similar_indices.append(j)
                    processed.add(j)
            
            if len(similar_indices) > 1:
                similar_groups.append(similar_indices)
        
        return similar_groups
    
    def deduplicate_similar_chunks(self, chunks: List[Tuple[Document, ChunkMetadata]]) -> List[Tuple[Document, ChunkMetadata]]:
        """Remove duplicate chunks, keeping the highest quality one from each group"""
        similar_groups = self.find_similar_chunks(chunks)
        
        # Mark chunks for removal
        to_remove = set()
        for group in similar_groups:
            # Keep the chunk with highest quality score
            best_chunk_idx = max(group, key=lambda idx: chunks[idx][1].quality_score or 0)
            for idx in group:
                if idx != best_chunk_idx:
                    to_remove.add(idx)
        
        # Return chunks that are not marked for removal
        return [chunk for i, chunk in enumerate(chunks) if i not in to_remove] 