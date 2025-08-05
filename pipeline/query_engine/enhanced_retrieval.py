"""
Enhanced Retrieval Module with Cohere Reranking Integration

This module integrates the advanced retrieval strategies from cohere_rerank_example.py
into the main pipeline, providing hybrid retrieval (dense + BM25) with Cohere reranking.
"""

import os
import sys
import asyncio
import logging
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi
from cohere import Client as CohereClient
from dotenv import load_dotenv

from ..processing.source_attribution import SourceAttribution, CitationFormat

# Load environment variables
load_dotenv()

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """Result from enhanced retrieval with metadata"""
    documents: List[Document]
    scores: List[float]
    retrieval_method: str
    processing_time: float
    total_candidates: int
    reranked_count: int
    metadata: Dict[str, Any] = field(default_factory=dict)


class EnhancedRetriever:
    """
    Enhanced retriever that integrates Cohere reranking with hybrid retrieval
    Based on the cohere_rerank_example.py strategy
    """
    
    def __init__(self,
                 qdrant_store: QdrantVectorStore,
                 collection_name: str = "documents",
                 embedding_model: str = "text-embedding-3-large",
                 cohere_api_key: Optional[str] = None,
                 qdrant_host: str = "52.23.202.165",
                 qdrant_port: int = 6333,
                 enable_bm25: bool = True,
                 enable_cohere_rerank: bool = True):
        """
        Initialize enhanced retriever
        
        Args:
            qdrant_store: Existing Qdrant vector store
            collection_name: Name of the Qdrant collection
            embedding_model: OpenAI embedding model
            cohere_api_key: Cohere API key for reranking
            qdrant_host: Qdrant host
            qdrant_port: Qdrant port
            enable_bm25: Whether to enable BM25 sparse retrieval
            enable_cohere_rerank: Whether to enable Cohere reranking
        """
        self.qdrant_store = qdrant_store
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.qdrant_host = qdrant_host
        self.qdrant_port = qdrant_port
        self.enable_bm25 = enable_bm25
        self.enable_cohere_rerank = enable_cohere_rerank
        
        # Initialize Cohere client
        self.cohere_api_key = cohere_api_key or os.getenv("COHERE_API_KEY")
        if self.enable_cohere_rerank and self.cohere_api_key:
            self.cohere_client = CohereClient(self.cohere_api_key)
        else:
            self.cohere_client = None
            if self.enable_cohere_rerank:
                logger.warning("Cohere reranking enabled but no API key found")
        
        # Initialize BM25 components
        self.bm25_corpus = None
        self.all_documents = None
        self.bm25_index = None
        
        # Initialize BM25 if enabled
        if self.enable_bm25:
            self._init_bm25_index()
        
        logger.info(f"Enhanced retriever initialized with BM25: {enable_bm25}, Cohere: {enable_cohere_rerank}")
    
    def _init_bm25_index(self):
        """Initialize BM25 index with all documents"""
        try:
            logger.info("Loading all documents for BM25 index...")
            
            # Load all documents from Qdrant
            self.all_documents = self.qdrant_store.similarity_search("", k=10000)
            
            # Create BM25 corpus
            self.bm25_corpus = [doc.page_content.split() for doc in self.all_documents]
            
            # Initialize BM25 index
            if self.bm25_corpus:
                self.bm25_index = BM25Okapi(self.bm25_corpus)
                logger.info(f"BM25 index initialized with {len(self.bm25_corpus)} documents")
            else:
                logger.warning("No documents found for BM25 index")
                
        except Exception as e:
            logger.error(f"Error initializing BM25 index: {e}")
            self.enable_bm25 = False
    
    async def retrieve(self,
                      query: str,
                      top_k: int = 20,
                      dense_k: int = 20,
                      bm25_k: int = 20,
                      rerank_top_n: int = 5,
                      similarity_threshold: float = 0.0) -> RetrievalResult:
        """
        Perform enhanced retrieval with hybrid search and Cohere reranking
        
        Args:
            query: Search query
            top_k: Total number of results to return after hybrid combination
            dense_k: Number of results from dense retrieval
            bm25_k: Number of results from BM25 retrieval
            rerank_top_n: Number of results to return after reranking
            similarity_threshold: Minimum similarity threshold for dense retrieval
            
        Returns:
            RetrievalResult with enhanced retrieval results
        """
        start_time = datetime.now()
        
        try:
            # Step 1: Hybrid Retrieval (Dense + BM25)
            hybrid_docs = await self._hybrid_retrieve(query, top_k, dense_k, bm25_k, similarity_threshold)
            
            if not hybrid_docs:
                return RetrievalResult(
                    documents=[],
                    scores=[],
                    retrieval_method="hybrid",
                    processing_time=(datetime.now() - start_time).total_seconds(),
                    total_candidates=0,
                    reranked_count=0,
                    metadata={"error": "No documents found in hybrid retrieval"}
                )
            
            # Step 2: Cohere Reranking (if enabled)
            if self.enable_cohere_rerank and self.cohere_client:
                final_docs = await self._cohere_rerank(query, hybrid_docs, rerank_top_n)
                retrieval_method = "hybrid_cohere_rerank"
            else:
                final_docs = hybrid_docs[:rerank_top_n]
                retrieval_method = "hybrid"
            
            # Step 3: Calculate scores and prepare results
            scores = self._calculate_final_scores(final_docs)
            
            processing_time = (datetime.now() - start_time).total_seconds()
            
            return RetrievalResult(
                documents=final_docs,
                scores=scores,
                retrieval_method=retrieval_method,
                processing_time=processing_time,
                total_candidates=len(hybrid_docs),
                reranked_count=len(final_docs),
                metadata={
                    "query": query,
                    "dense_enabled": True,
                    "bm25_enabled": self.enable_bm25,
                    "cohere_enabled": self.enable_cohere_rerank and self.cohere_client is not None,
                    "hybrid_candidates": len(hybrid_docs),
                    "final_results": len(final_docs)
                }
            )
            
        except Exception as e:
            logger.error(f"Error in enhanced retrieval: {e}")
            processing_time = (datetime.now() - start_time).total_seconds()
            
            return RetrievalResult(
                documents=[],
                scores=[],
                retrieval_method="error",
                processing_time=processing_time,
                total_candidates=0,
                reranked_count=0,
                metadata={"error": str(e)}
            )
    
    async def _hybrid_retrieve(self,
                              query: str,
                              top_k: int,
                              dense_k: int,
                              bm25_k: int,
                              similarity_threshold: float) -> List[Document]:
        """
        Perform hybrid retrieval combining dense and sparse (BM25) methods
        """
        # Dense retrieval using Qdrant
        dense_docs = self.qdrant_store.similarity_search(
            query, 
            k=dense_k,
            score_threshold=similarity_threshold
        )
        
        # BM25 sparse retrieval (if enabled)
        sparse_docs = []
        if self.enable_bm25 and self.bm25_index and self.all_documents:
            sparse_docs = self._bm25_retrieve(query, bm25_k)
        
        # Combine and deduplicate
        combined_docs = self._combine_and_deduplicate(dense_docs, sparse_docs)
        
        # Return top_k results
        return combined_docs[:top_k]
    
    def _bm25_retrieve(self, query: str, k: int) -> List[Document]:
        """
        Perform BM25 sparse retrieval
        """
        if not self.bm25_index or not self.all_documents:
            return []
        
        try:
            # Tokenize query
            query_tokens = query.split()
            
            # Get BM25 scores
            bm25_scores = self.bm25_index.get_scores(query_tokens)
            
            # Get top k indices
            top_indices = sorted(
                range(len(bm25_scores)), 
                key=lambda i: bm25_scores[i], 
                reverse=True
            )[:k]
            
            # Filter out zero scores and return documents
            sparse_docs = [
                self.all_documents[i] for i in top_indices 
                if bm25_scores[i] > 0
            ]
            
            return sparse_docs
            
        except Exception as e:
            logger.error(f"Error in BM25 retrieval: {e}")
            return []
    
    def _combine_and_deduplicate(self, 
                                dense_docs: List[Document], 
                                sparse_docs: List[Document]) -> List[Document]:
        """
        Combine dense and sparse results and remove duplicates
        """
        seen = set()
        combined = []
        
        # Process dense docs first (they typically have higher quality)
        for doc in dense_docs:
            key = (doc.page_content, str(doc.metadata))
            if key not in seen:
                combined.append(doc)
                seen.add(key)
        
        # Add sparse docs that aren't duplicates
        for doc in sparse_docs:
            key = (doc.page_content, str(doc.metadata))
            if key not in seen:
                combined.append(doc)
                seen.add(key)
        
        return combined
    
    async def _cohere_rerank(self, 
                           query: str, 
                           documents: List[Document], 
                           top_n: int) -> List[Document]:
        """
        Perform Cohere reranking on retrieved documents
        """
        if not self.cohere_client or not documents:
            return documents[:top_n]
        
        try:
            # Extract texts for reranking
            texts = [doc.page_content for doc in documents]
            
            # Perform reranking
            rerank_results = self.cohere_client.rerank(
                query=query,
                documents=texts,
                top_n=top_n
            )
            
            # Get reranked documents
            reranked_docs = [
                documents[result.index] for result in rerank_results.results
            ]
            
            # Add reranking scores to metadata
            for i, (doc, result) in enumerate(zip(reranked_docs, rerank_results.results)):
                doc.metadata['cohere_rerank_score'] = result.relevance_score
                doc.metadata['cohere_rerank_position'] = i + 1
            
            return reranked_docs
            
        except Exception as e:
            logger.error(f"Error in Cohere reranking: {e}")
            return documents[:top_n]
    
    def _calculate_final_scores(self, documents: List[Document]) -> List[float]:
        """
        Calculate final scores for documents
        """
        scores = []
        for doc in documents:
            # Use Cohere rerank score if available
            if 'cohere_rerank_score' in doc.metadata:
                scores.append(doc.metadata['cohere_rerank_score'])
            # Otherwise use a default score based on position
            else:
                scores.append(1.0 / (len(scores) + 1))
        
        return scores
    
    def get_retrieval_stats(self) -> Dict[str, Any]:
        """
        Get retrieval system statistics
        """
        stats = {
            "embedding_model": self.embedding_model,
            "collection_name": self.collection_name,
            "bm25_enabled": self.enable_bm25,
            "cohere_enabled": self.enable_cohere_rerank,
            "cohere_available": self.cohere_client is not None,
            "total_documents": len(self.all_documents) if self.all_documents else 0,
            "bm25_corpus_size": len(self.bm25_corpus) if self.bm25_corpus else 0
        }
        
        return stats
    
    async def refresh_bm25_index(self):
        """
        Refresh the BM25 index with latest documents
        """
        if self.enable_bm25:
            logger.info("Refreshing BM25 index...")
            self._init_bm25_index()
            logger.info("BM25 index refreshed")


class EnhancedRetrievalIntegration:
    """
    Integration class to connect enhanced retrieval with the existing query engine
    """
    
    def __init__(self, enhanced_retriever: EnhancedRetriever):
        self.enhanced_retriever = enhanced_retriever
        self.logger = logging.getLogger(__name__)
    
    async def perform_enhanced_search(self,
                                    query: str,
                                    enhanced_query: str,
                                    max_sources: int = 5,
                                    retrieval_params: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Perform enhanced search using the integrated retrieval system
        
        Args:
            query: Original query
            enhanced_query: Context-enhanced query
            max_sources: Maximum number of sources to return
            retrieval_params: Additional retrieval parameters
            
        Returns:
            List of search results with enhanced metadata
        """
        # Set default retrieval parameters
        params = {
            "top_k": 20,
            "dense_k": 20,
            "bm25_k": 20,
            "rerank_top_n": max_sources,
            "similarity_threshold": 0.0
        }
        
        if retrieval_params:
            params.update(retrieval_params)
        
        # Use enhanced query for better results
        search_query = enhanced_query if enhanced_query.strip() else query
        
        # Perform enhanced retrieval
        retrieval_result = await self.enhanced_retriever.retrieve(
            query=search_query,
            **params
        )
        
        # Convert to expected format for query engine
        search_results = []
        
        for i, (doc, score) in enumerate(zip(retrieval_result.documents, retrieval_result.scores)):
            result = {
                'id': doc.metadata.get('id', f"doc_{i}"),
                'text': doc.page_content,
                'score': score,
                'metadata': doc.metadata,
                'source_type': doc.metadata.get('file_type', 'document'),
                'title': doc.metadata.get('file_name', 'Unknown Document'),
                'authors': doc.metadata.get('authors', []),
                'publication_date': doc.metadata.get('publication_date'),
                'url': doc.metadata.get('source', ''),
                'page_number': doc.metadata.get('page_number'),
                'section': doc.metadata.get('section_title'),
                'retrieval_method': retrieval_result.retrieval_method,
                'retrieval_metadata': {
                    'processing_time': retrieval_result.processing_time,
                    'total_candidates': retrieval_result.total_candidates,
                    'reranked_count': retrieval_result.reranked_count,
                    'cohere_rerank_score': doc.metadata.get('cohere_rerank_score'),
                    'cohere_rerank_position': doc.metadata.get('cohere_rerank_position')
                }
            }
            
            search_results.append(result)
        
        self.logger.info(f"Enhanced retrieval completed: {len(search_results)} results in {retrieval_result.processing_time:.2f}s using {retrieval_result.retrieval_method}")
        
        return search_results


# Utility functions for integration
async def create_enhanced_retriever(qdrant_store: QdrantVectorStore,
                                   **kwargs) -> EnhancedRetriever:
    """
    Factory function to create an enhanced retriever
    """
    return EnhancedRetriever(qdrant_store, **kwargs)


def integrate_with_query_engine(query_engine, enhanced_retriever: EnhancedRetriever):
    """
    Integrate enhanced retrieval with existing query engine
    """
    integration = EnhancedRetrievalIntegration(enhanced_retriever)
    
    # Replace the query engine's _perform_vector_search method
    original_search = query_engine._perform_vector_search
    
    async def enhanced_search(query, context, max_sources):
        """Enhanced search method that uses Cohere reranking"""
        return await integration.perform_enhanced_search(
            query=query,
            enhanced_query=query,  # Could be enhanced with context
            max_sources=max_sources
        )
    
    query_engine._perform_vector_search = enhanced_search
    query_engine.enhanced_retriever = enhanced_retriever
    
    return query_engine 