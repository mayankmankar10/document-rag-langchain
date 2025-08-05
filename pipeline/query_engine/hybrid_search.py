"""
Hybrid Search Implementation
Combines BM25 and semantic search for enhanced retrieval performance.
"""

import logging
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass
from rank_bm25 import BM25Okapi
import cohere
from qdrant_client import QdrantClient
from qdrant_client.models import SearchRequest, Filter
import asyncio
import threading
import time
import pickle
import os
from pathlib import Path
import json
import hashlib

logger = logging.getLogger(__name__)

@dataclass
class IndexingProgress:
    """Track BM25 indexing progress"""
    total_documents: int
    processed_documents: int
    current_document: str
    start_time: float
    estimated_completion: Optional[float] = None
    status: str = "idle"  # idle, building, complete, error

class BM25IndexManager:
    """Manages BM25 index with caching, incremental updates, and background processing"""
    
    def __init__(self, cache_dir: str = ".bm25_cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        self.index_file = self.cache_dir / "bm25_index.pkl"
        self.metadata_file = self.cache_dir / "index_metadata.json"
        self.document_fingerprints_file = self.cache_dir / "document_fingerprints.json"
        self.progress = IndexingProgress(0, 0, "", time.time())
        self._lock = threading.Lock()
        
    def _generate_document_fingerprint(self, document: Dict[str, Any]) -> str:
        """Generate a unique fingerprint for a document based on content and metadata"""
        
        # Create fingerprint from document content and key metadata
        fingerprint_data = {
            'id': document.get('id', ''),
            'content_hash': hashlib.md5(document.get('content', '').encode()).hexdigest(),
            'source_file_id': document.get('metadata', {}).get('source_file_id', ''),
            'page_number': document.get('metadata', {}).get('page_number', 1),
            'chunk_index': document.get('metadata', {}).get('chunk_index', 0)
        }
        
        fingerprint_str = json.dumps(fingerprint_data, sort_keys=True)
        return hashlib.sha256(fingerprint_str.encode()).hexdigest()
    
    def _load_document_fingerprints(self) -> Dict[str, str]:
        """Load existing document fingerprints"""
        try:
            if self.document_fingerprints_file.exists():
                with open(self.document_fingerprints_file, 'r') as f:
                    return json.load(f)
            return {}
        except Exception as e:
            logger.error(f"Failed to load document fingerprints: {e}")
            return {}
    
    def _save_document_fingerprints(self, fingerprints: Dict[str, str]):
        """Save document fingerprints"""
        try:
            with open(self.document_fingerprints_file, 'w') as f:
                json.dump(fingerprints, f)
        except Exception as e:
            logger.error(f"Failed to save document fingerprints: {e}")
    
    def get_incremental_documents(self, documents: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Separate documents into new (to index) and existing (already indexed)"""
        existing_fingerprints = self._load_document_fingerprints()
        new_documents = []
        existing_documents = []
        
        for doc in documents:
            fingerprint = self._generate_document_fingerprint(doc)
            doc_id = doc.get('id', '')
            
            if fingerprint not in existing_fingerprints:
                new_documents.append(doc)
            else:
                existing_documents.append(doc)
        
        logger.info(f"Incremental indexing: {len(new_documents)} new documents, {len(existing_documents)} existing")
        return new_documents, existing_documents
    
    def save_index(self, bm25_index: BM25Okapi, document_texts: List[List[str]], document_ids: List[str], documents: List[Dict[str, Any]] = None):
        """Save BM25 index to cache with document fingerprints"""
        try:
            with self._lock:
                # Save index
                with open(self.index_file, 'wb') as f:
                    pickle.dump({
                        'bm25_index': bm25_index,
                        'document_texts': document_texts,
                        'document_ids': document_ids,
                        'timestamp': time.time()
                    }, f)
                
                # Update document fingerprints if documents provided
                if documents:
                    existing_fingerprints = self._load_document_fingerprints()
                    for doc in documents:
                        fingerprint = self._generate_document_fingerprint(doc)
                        doc_id = doc.get('id', '')
                        existing_fingerprints[doc_id] = fingerprint
                    self._save_document_fingerprints(existing_fingerprints)
                
                # Save metadata
                metadata = {
                    'total_documents': len(document_ids),
                    'timestamp': time.time(),
                    'index_size_mb': os.path.getsize(self.index_file) / (1024 * 1024),
                    'fingerprints_count': len(self._load_document_fingerprints())
                }
                with open(self.metadata_file, 'w') as f:
                    json.dump(metadata, f)
                
                logger.info(f"BM25 index cached successfully: {metadata['index_size_mb']:.2f}MB, {metadata['fingerprints_count']} fingerprints")
                
        except Exception as e:
            logger.error(f"Failed to save BM25 index: {e}")
    
    def load_index(self) -> Optional[Tuple[BM25Okapi, List[List[str]], List[str]]]:
        """Load BM25 index from cache"""
        try:
            if not self.index_file.exists():
                return None
            
            # Check if cache is recent (less than 7 days old for better persistence)
            cache_age = time.time() - os.path.getmtime(self.index_file)
            if cache_age > 604800:  # 7 days
                logger.info("BM25 cache is stale, will rebuild")
                return None
            
            with open(self.index_file, 'rb') as f:
                data = pickle.load(f)
                
            logger.info(f"BM25 index loaded from cache: {len(data['document_ids'])} documents")
            return data['bm25_index'], data['document_texts'], data['document_ids']
            
        except Exception as e:
            logger.error(f"Failed to load BM25 index from cache: {e}")
            return None
    
    def clear_cache(self):
        """Clear all cached data"""
        try:
            if self.index_file.exists():
                self.index_file.unlink()
            if self.metadata_file.exists():
                self.metadata_file.unlink()
            if self.document_fingerprints_file.exists():
                self.document_fingerprints_file.unlink()
            logger.info("BM25 cache cleared")
        except Exception as e:
            logger.error(f"Failed to clear cache: {e}")
    
    def get_progress(self) -> IndexingProgress:
        """Get current indexing progress"""
        with self._lock:
            return self.progress
    
    def update_progress(self, processed: int, total: int, current_doc: str = ""):
        """Update indexing progress"""
        with self._lock:
            self.progress.processed_documents = processed
            self.progress.total_documents = total
            self.progress.current_document = current_doc
            
            if processed > 0 and total > 0:
                elapsed = time.time() - self.progress.start_time
                rate = processed / elapsed
                remaining = (total - processed) / rate if rate > 0 else 0
                self.progress.estimated_completion = time.time() + remaining

@dataclass
class SearchResult:
    """Represents a search result with combined scores"""
    document_id: str
    content: str
    bm25_score: float
    semantic_score: float
    combined_score: float
    metadata: Dict[str, Any]

class HybridSearchEngine:
    """
    Hybrid search engine that combines BM25 and semantic search
    """
    
    def __init__(
        self,
        qdrant_client: QdrantClient,
        collection_name: str,
        cohere_api_key: str,
        bm25_weight: float = 0.5,
        semantic_weight: float = 0.5,
        enable_reranking: bool = True,
        enable_caching: bool = True
    ):
        self.qdrant_client = qdrant_client
        self.collection_name = collection_name
        self.cohere_client = cohere.Client(cohere_api_key)
        self.bm25_weight = bm25_weight
        self.semantic_weight = semantic_weight
        self.enable_reranking = enable_reranking
        self.enable_caching = enable_caching
        
        # Initialize BM25 with caching
        self.bm25_index = None
        self.document_texts = []
        self.document_ids = []
        self.index_manager = BM25IndexManager() if enable_caching else None
        
        logger.info(f"Initialized HybridSearchEngine with weights: BM25={bm25_weight}, Semantic={semantic_weight}, Caching={enable_caching}")
    
    def build_bm25_index_incremental(self, documents: List[Dict[str, Any]], use_cache: bool = True):
        """
        Build BM25 index incrementally - only process new documents
        """
        logger.info(f"Building BM25 index incrementally for {len(documents)} documents")
        
        # Try to load existing index first
        if use_cache and self.index_manager:
            cached_data = self.index_manager.load_index()
            if cached_data:
                self.bm25_index, self.document_texts, self.document_ids = cached_data
                logger.info(f"Loaded existing BM25 index with {len(self.document_texts)} documents")
                
                # Get incremental documents
                new_documents, existing_documents = self.index_manager.get_incremental_documents(documents)
                
                if not new_documents:
                    logger.info("No new documents to index - using existing index")
                    return
                
                logger.info(f"Processing {len(new_documents)} new documents incrementally")
                
                # Add new documents to existing index
                self._add_documents_to_existing_index(new_documents)
                return
        
        # Fall back to full build if no cache or no existing index
        self.build_bm25_index(documents, use_cache)
    
    def _add_documents_to_existing_index(self, new_documents: List[Dict[str, Any]]):
        """
        Add new documents to existing BM25 index efficiently
        """
        if not self.bm25_index:
            logger.warning("No existing BM25 index to add documents to")
            return
        
        # Prepare new document texts
        new_texts = []
        new_ids = []
        
        for doc in new_documents:
            content = doc.get('content', '')
            if content:
                tokens = content.lower().split()
                new_texts.append(tokens)
                new_ids.append(doc.get('id', ''))
        
        if not new_texts:
            logger.warning("No valid content found in new documents")
            return
        
        # BM25Okapi doesn't support add_documents, so we need to rebuild with all documents
        # Combine existing and new documents
        all_texts = self.document_texts + new_texts
        all_ids = self.document_ids + new_ids
        
        # Rebuild the index with all documents
        self.bm25_index = BM25Okapi(all_texts)
        self.document_texts = all_texts
        self.document_ids = all_ids
        
        # Save updated index
        if self.index_manager:
            self.index_manager.save_index(
                self.bm25_index, 
                self.document_texts, 
                self.document_ids, 
                new_documents
            )
        
        logger.info(f"Added {len(new_texts)} new documents to BM25 index. Total: {len(self.document_texts)}")
    
    def build_bm25_index(self, documents: List[Dict[str, Any]], use_cache: bool = True):
        """
        Build BM25 index from documents with caching support
        """
        logger.info(f"Building BM25 index for {len(documents)} documents")
        
        # Try to load from cache first
        if use_cache and self.index_manager:
            cached_data = self.index_manager.load_index()
            if cached_data:
                self.bm25_index, self.document_texts, self.document_ids = cached_data
                logger.info(f"BM25 index loaded from cache: {len(self.document_texts)} documents")
                return
        
        # Build index from scratch
        self.document_texts = []
        self.document_ids = []
        
        # Update progress
        if self.index_manager:
            self.index_manager.progress.status = "building"
            self.index_manager.progress.start_time = time.time()
        
        for i, doc in enumerate(documents):
            content = doc.get('content', '')
            if content:
                # Tokenize the content for BM25
                tokens = content.lower().split()
                self.document_texts.append(tokens)
                self.document_ids.append(doc.get('id', ''))
            
            # Update progress every 10 documents
            if self.index_manager and i % 10 == 0:
                self.index_manager.update_progress(i + 1, len(documents), doc.get('id', ''))
        
        if self.document_texts:
            self.bm25_index = BM25Okapi(self.document_texts)
            
            # Save to cache
            if self.index_manager:
                self.index_manager.save_index(self.bm25_index, self.document_texts, self.document_ids, documents)
                self.index_manager.progress.status = "complete"
            
            logger.info(f"BM25 index built successfully with {len(self.document_texts)} documents")
        else:
            logger.warning("No documents with content found for BM25 indexing")
            if self.index_manager:
                self.index_manager.progress.status = "error"
    
    def build_bm25_index_async(self, documents: List[Dict[str, Any]], use_cache: bool = True):
        """
        Build BM25 index asynchronously in background
        """
        def _build_in_background():
            try:
                self.build_bm25_index(documents, use_cache)
            except Exception as e:
                logger.error(f"Background BM25 indexing failed: {e}")
                if self.index_manager:
                    self.index_manager.progress.status = "error"
        
        # Start background thread
        thread = threading.Thread(target=_build_in_background, daemon=True)
        thread.start()
        
        logger.info("BM25 index building started in background")
        return thread
    
    def get_indexing_progress(self) -> Optional[IndexingProgress]:
        """Get current indexing progress"""
        if self.index_manager:
            return self.index_manager.get_progress()
        return None
    
    def add_documents_to_bm25(self, new_documents: List[Dict[str, Any]]):
        """
        Incrementally add new documents to existing BM25 index
        """
        if not self.bm25_index:
            logger.warning("BM25 index not initialized, building from scratch")
            self.build_bm25_index(new_documents)
            return
        
        logger.info(f"Adding {len(new_documents)} new documents to BM25 index")
        
        new_texts = []
        new_ids = []
        
        for doc in new_documents:
            content = doc.get('content', '')
            if content:
                tokens = content.lower().split()
                new_texts.append(tokens)
                new_ids.append(doc.get('id', ''))
        
        if new_texts:
            # BM25Okapi doesn't support add_documents, so rebuild with all documents
            all_texts = self.document_texts + new_texts
            all_ids = self.document_ids + new_ids
            
            # Rebuild the index with all documents
            self.bm25_index = BM25Okapi(all_texts)
            self.document_texts = all_texts
            self.document_ids = all_ids
            
            logger.info(f"Successfully added {len(new_texts)} documents to BM25 index. Total: {len(self.document_texts)}")
        else:
            logger.warning("No new documents with content found")
    
    def remove_documents_from_bm25(self, document_ids: List[str]):
        """
        Remove documents from BM25 index (rebuilds index without specified documents)
        """
        if not self.bm25_index:
            logger.warning("BM25 index not initialized")
            return
        
        logger.info(f"Removing {len(document_ids)} documents from BM25 index")
        
        # Create new lists without the specified documents
        new_texts = []
        new_ids = []
        
        for i, doc_id in enumerate(self.document_ids):
            if doc_id not in document_ids:
                new_texts.append(self.document_texts[i])
                new_ids.append(doc_id)
        
        # Rebuild index with remaining documents
        if new_texts:
            self.document_texts = new_texts
            self.document_ids = new_ids
            self.bm25_index = BM25Okapi(self.document_texts)
            logger.info(f"BM25 index rebuilt with {len(new_texts)} documents after removal")
        else:
            logger.warning("No documents remaining after removal")
            self.bm25_index = None
            self.document_texts = []
            self.document_ids = []
    
    def get_bm25_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the BM25 index
        """
        return {
            'total_documents': len(self.document_texts),
            'document_ids': self.document_ids,
            'index_built': self.bm25_index is not None,
            'vocabulary_size': len(self.bm25_index.get_scores([])) if self.bm25_index else 0
        }
    
    def bm25_search(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        Perform BM25 search
        """
        if not self.bm25_index:
            logger.warning("BM25 index not built, returning empty results")
            return []
        
        # Tokenize query
        query_tokens = query.lower().split()
        
        # Get BM25 scores
        scores = self.bm25_index.get_scores(query_tokens)
        
        # Create list of (doc_id, score) tuples
        doc_scores = list(zip(self.document_ids, scores))
        
        # Sort by score (descending) and return top_k
        doc_scores.sort(key=lambda x: x[1], reverse=True)
        
        return doc_scores[:top_k]
    
    def semantic_search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """
        Perform semantic search using Qdrant with OpenAI embeddings
        """
        try:
            # Use OpenAI embeddings to match the collection dimension (3072)
            from langchain_openai import OpenAIEmbeddings
            import os
            
            openai_api_key = os.getenv("OPENAI_API_KEY")
            if not openai_api_key:
                logger.error("OPENAI_API_KEY not found for semantic search")
                return []
            
            embeddings = OpenAIEmbeddings(
                model="text-embedding-3-large",
                openai_api_key=openai_api_key
            )
            
            # Generate query embedding using OpenAI
            query_embedding = embeddings.embed_query(query)
            
            # Search in Qdrant
            search_results = self.qdrant_client.search(
                collection_name=self.collection_name,
                query_vector=query_embedding,
                limit=top_k,
                with_payload=True,
                with_vectors=False
            )
            
            return search_results
            
        except Exception as e:
            logger.error(f"Error in semantic search: {e}")
            return []
    
    def normalize_scores(self, scores: List[float]) -> List[float]:
        """
        Normalize scores to 0-1 range using min-max scaling
        """
        if not scores:
            return []
        
        min_score = min(scores)
        max_score = max(scores)
        
        if max_score == min_score:
            return [1.0] * len(scores)
        
        return [(score - min_score) / (max_score - min_score) for score in scores]
    
    def combine_results(
        self,
        bm25_results: List[Tuple[str, float]],
        semantic_results: List[Dict[str, Any]]
    ) -> List[SearchResult]:
        """
        Combine BM25 and semantic search results
        """
        # Create mapping for easy lookup
        bm25_map = {doc_id: score for doc_id, score in bm25_results}
        semantic_map = {result.id: result.score for result in semantic_results}
        
        # Get all unique document IDs
        all_doc_ids = set(bm25_map.keys()) | set(semantic_map.keys())
        
        # Normalize scores
        bm25_scores = [bm25_map.get(doc_id, 0.0) for doc_id in all_doc_ids]
        semantic_scores = [semantic_map.get(doc_id, 0.0) for doc_id in all_doc_ids]
        
        normalized_bm25 = self.normalize_scores(bm25_scores)
        normalized_semantic = self.normalize_scores(semantic_scores)
        
        # Combine results
        combined_results = []
        for i, doc_id in enumerate(all_doc_ids):
            bm25_score = normalized_bm25[i]
            semantic_score = normalized_semantic[i]
            
            # Weighted combination
            combined_score = (
                self.bm25_weight * bm25_score + 
                self.semantic_weight * semantic_score
            )
            
            # Get document content and metadata
            content = ""
            metadata = {}
            
            # Try to get from semantic results first (has more info)
            for result in semantic_results:
                if result.id == doc_id:
                    # The content is stored directly in the payload, not in a nested 'content' field
                    # Check different possible locations for content
                    payload = result.payload
                    logger.debug(f"Payload for document {doc_id}: {payload}")
                    
                    if isinstance(payload, dict):
                        # Try different possible content field names
                        content = (payload.get('content', '') or 
                                 payload.get('page_content', '') or 
                                 payload.get('text', '') or 
                                 payload.get('chunk_content', ''))
                        
                        logger.debug(f"Extracted content for document {doc_id}: {content[:100]}...")
                        
                        # Use the payload as metadata, but remove content to avoid duplication
                        metadata = payload.copy()
                        # Remove content fields from metadata to avoid duplication
                        for content_field in ['content', 'page_content', 'text', 'chunk_content']:
                            metadata.pop(content_field, None)
                        
                        # Ensure Google Drive URL is properly extracted
                        if 'google_drive_url' in metadata and metadata['google_drive_url']:
                            logger.debug(f"Found Google Drive URL for document {doc_id}: {metadata['google_drive_url']}")
                        else:
                            logger.debug(f"No Google Drive URL found for document {doc_id}")
                            # Try alternative field names
                            metadata['google_drive_url'] = (metadata.get('source_url', '') or 
                                                          metadata.get('drive_url', '') or 
                                                          metadata.get('url', ''))
                    break
            
            combined_results.append(SearchResult(
                document_id=doc_id,
                content=content,
                bm25_score=bm25_score,
                semantic_score=semantic_score,
                combined_score=combined_score,
                metadata=metadata
            ))
        
        # Sort by combined score
        combined_results.sort(key=lambda x: x.combined_score, reverse=True)
        
        return combined_results
    
    def search(
        self,
        query: str,
        top_k: int = 10,
        filter_conditions: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """
        Perform hybrid search combining BM25 and semantic search
        """
        logger.info(f"Performing hybrid search for query: '{query}'")
        
        try:
            # Check if BM25 is enabled (weight > 0)
            if self.bm25_weight > 0:
                # Perform BM25 search
                bm25_results = self.bm25_search(query, top_k)
                logger.debug(f"BM25 search returned {len(bm25_results)} results")
            else:
                # Skip BM25 search when disabled
                bm25_results = []
                logger.debug("BM25 search skipped (weight = 0)")
            
            # Perform semantic search
            semantic_results = self.semantic_search(query, top_k)
            logger.debug(f"Semantic search returned {len(semantic_results)} results")
            
            # If only semantic search is enabled, return semantic results directly
            if self.bm25_weight == 0 and self.semantic_weight > 0:
                # Convert semantic results to SearchResult format
                results = []
                for result in semantic_results:
                    # Extract content from payload using the same logic as combine_results
                    payload = result.payload
                    content = ""
                    metadata = {}
                    
                    logger.debug(f"Semantic-only payload for document {result.id}: {payload}")
                    
                    if isinstance(payload, dict):
                        # Try different possible content field names
                        content = (payload.get('content', '') or 
                                 payload.get('page_content', '') or 
                                 payload.get('text', '') or 
                                 payload.get('chunk_content', ''))
                        
                        logger.debug(f"Semantic-only extracted content for document {result.id}: {content[:100]}...")
                        
                        # Use the payload as metadata, but remove content to avoid duplication
                        metadata = payload.copy()
                        # Remove content fields from metadata to avoid duplication
                        for content_field in ['content', 'page_content', 'text', 'chunk_content']:
                            metadata.pop(content_field, None)
                        
                        # Ensure Google Drive URL is properly extracted
                        if 'google_drive_url' in metadata and metadata['google_drive_url']:
                            logger.debug(f"Found Google Drive URL for document {result.id}: {metadata['google_drive_url']}")
                        else:
                            logger.debug(f"No Google Drive URL found for document {result.id}")
                            # Try alternative field names
                            metadata['google_drive_url'] = (metadata.get('source_url', '') or 
                                                          metadata.get('drive_url', '') or 
                                                          metadata.get('url', ''))
                    
                    results.append(SearchResult(
                        document_id=result.id,
                        content=content,
                        bm25_score=0.0,
                        semantic_score=result.score,
                        combined_score=result.score,
                        metadata=metadata
                    ))
                
                # Apply reranking if enabled
                if self.enable_reranking and results:
                    results = self.rerank_results(query, results)
                
                logger.info(f"Semantic-only search completed, returning {len(results)} results")
                return results[:top_k]
            
            # Combine results (hybrid mode)
            combined_results = self.combine_results(bm25_results, semantic_results)
            
            # Apply reranking if enabled
            if self.enable_reranking and combined_results:
                combined_results = self.rerank_results(query, combined_results)
            
            logger.info(f"Hybrid search completed, returning {len(combined_results)} results")
            return combined_results[:top_k]
            
        except Exception as e:
            logger.error(f"Error in hybrid search: {e}")
            return []
    
    def rerank_results(self, query: str, results: List[SearchResult]) -> List[SearchResult]:
        """
        Rerank results using Cohere's rerank API
        """
        try:
            if not results:
                return results
            
            # Prepare documents for reranking
            documents = [result.content for result in results]
            
            # Perform reranking
            rerank_response = self.cohere_client.rerank(
                query=query,
                documents=documents,
                top_n=len(documents),
                model="rerank-english-v3.0"  # Use the correct model name
            )
            
            # Update results with rerank scores
            for i, result in enumerate(results):
                if i < len(rerank_response.results):
                    rerank_score = rerank_response.results[i].relevance_score
                    # Update combined score to include rerank
                    result.combined_score = (result.combined_score + rerank_score) / 2
            
            # Resort by updated combined score
            results.sort(key=lambda x: x.combined_score, reverse=True)
            
            logger.debug(f"Reranking completed for {len(results)} results")
            return results
            
        except Exception as e:
            logger.error(f"Error in reranking: {e}")
            return results
    
    def update_weights(self, bm25_weight: float, semantic_weight: float):
        """
        Update the weights for BM25 and semantic search
        """
        self.bm25_weight = bm25_weight
        self.semantic_weight = semantic_weight
        logger.info(f"Updated weights: BM25={bm25_weight}, Semantic={semantic_weight}")
    
    def get_search_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the search engine
        """
        return {
            "bm25_documents": len(self.document_texts) if self.document_texts else 0,
            "bm25_weight": self.bm25_weight,
            "semantic_weight": self.semantic_weight,
            "enable_reranking": self.enable_reranking,
            "collection_name": self.collection_name
        } 

    def build_bm25_index_from_chunks(self, documents: List[Dict[str, Any]], group_by_page: bool = True):
        """
        Build BM25 index from document chunks with optional page grouping
        """
        logger.info(f"Building BM25 index for {len(documents)} chunks")
        
        if group_by_page:
            # Group chunks by page for more efficient indexing
            grouped_documents = self._group_chunks_by_page(documents)
            logger.info(f"Grouped into {len(grouped_documents)} page-level documents")
        else:
            grouped_documents = documents
        
        # Build index from grouped documents
        self.build_bm25_index(grouped_documents)
    
    def _group_chunks_by_page(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Group chunks by page to reduce BM25 document count
        """
        page_groups = {}
        
        for chunk in chunks:
            # Get page identifier
            file_id = chunk.get('metadata', {}).get('source_file_id', chunk.get('id', ''))
            page_number = chunk.get('metadata', {}).get('page_number', 1)
            page_key = f"{file_id}_page_{page_number}"
            
            if page_key not in page_groups:
                page_groups[page_key] = {
                    'id': page_key,
                    'content': '',
                    'metadata': {
                        'source_file_id': file_id,
                        'page_number': page_number,
                        'source_file_name': chunk.get('metadata', {}).get('source_file_name', ''),
                        'chunk_count': 0
                    }
                }
            
            # Append chunk content to page content
            page_groups[page_key]['content'] += ' ' + chunk.get('content', '')
            page_groups[page_key]['metadata']['chunk_count'] += 1
        
        # Convert to list
        grouped_docs = list(page_groups.values())
        
        logger.info(f"Grouped {len(chunks)} chunks into {len(grouped_docs)} page-level documents")
        return grouped_docs
    
    def _group_chunks_by_section(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Group chunks by section for very large documents
        """
        section_groups = {}
        
        for chunk in chunks:
            # Get section identifier
            file_id = chunk.get('metadata', {}).get('source_file_id', chunk.get('id', ''))
            section_title = chunk.get('metadata', {}).get('section_title', 'default')
            section_key = f"{file_id}_section_{section_title}"
            
            if section_key not in section_groups:
                section_groups[section_key] = {
                    'id': section_key,
                    'content': '',
                    'metadata': {
                        'source_file_id': file_id,
                        'section_title': section_title,
                        'source_file_name': chunk.get('metadata', {}).get('source_file_name', ''),
                        'chunk_count': 0
                    }
                }
            
            # Append chunk content to section content
            section_groups[section_key]['content'] += ' ' + chunk.get('content', '')
            section_groups[section_key]['metadata']['chunk_count'] += 1
        
        # Convert to list
        grouped_docs = list(section_groups.values())
        
        logger.info(f"Grouped {len(chunks)} chunks into {len(grouped_docs)} section-level documents")
        return grouped_docs 