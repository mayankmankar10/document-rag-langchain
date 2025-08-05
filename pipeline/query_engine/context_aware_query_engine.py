"""
Context-Aware Query Engine for Document RAG System

This module provides a comprehensive query engine that integrates:
- Conversation context management
- Vector database retrieval
- Source attribution
- Metadata tracking
- Response generation with citations
"""

import asyncio
import logging
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import json

from ..context_management.conversation_context import ConversationContextManager, ConversationMessage, MessageType
from ..context_management.rag_context_integration import ContextAwareRAGProcessor
from ..processing.source_attribution import SourceAttributionManager, SourceAttribution, CitationFormat
from ..state_management.metadata_tracker import MetadataTracker, MetadataType
from .enhanced_retrieval import EnhancedRetriever, EnhancedRetrievalIntegration
from langchain_qdrant import QdrantVectorStore


class QueryType(Enum):
    """Types of queries supported by the system"""
    SIMPLE = "simple"
    CONTEXTUAL = "contextual"
    FOLLOW_UP = "follow_up"
    CLARIFICATION = "clarification"
    SUMMARY = "summary"


class QueryComplexity(Enum):
    """Complexity levels for queries"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    VERY_HIGH = "very_high"


@dataclass
class QueryResult:
    """Result of a query processing operation"""
    query: str
    response: str
    sources: List[SourceAttribution]
    confidence: float
    query_type: QueryType
    complexity: QueryComplexity
    processing_time: float
    context_used: bool
    metadata: Dict[str, Any] = field(default_factory=dict)
    citations: List[str] = field(default_factory=list)
    session_id: Optional[str] = None
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class QueryContext:
    """Context information for query processing"""
    session_id: str
    user_id: Optional[str] = None
    conversation_history: List[ConversationMessage] = field(default_factory=list)
    current_topic: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    preferences: Dict[str, Any] = field(default_factory=dict)


class ContextAwareQueryEngine:
    """
    Main query engine that provides context-aware query processing
    by integrating all components of the document RAG system.
    """
    
    def __init__(
        self,
        qdrant_store: QdrantVectorStore,
        conversation_manager: ConversationContextManager,
        source_attribution_manager: SourceAttributionManager,
        metadata_tracker: MetadataTracker,
        rag_processor: ContextAwareRAGProcessor,
        max_context_length: int = 4000,
        similarity_threshold: float = 0.7,
        max_results: int = 10,
        enable_enhanced_retrieval: bool = True,
        enable_cohere_rerank: bool = True,
        enable_bm25: bool = True
    ):
        self.qdrant_store = qdrant_store
        self.conversation_manager = conversation_manager
        self.source_attribution_manager = source_attribution_manager
        self.metadata_tracker = metadata_tracker
        self.rag_processor = rag_processor
        self.max_context_length = max_context_length
        self.similarity_threshold = similarity_threshold
        self.max_results = max_results
        
        self.logger = logging.getLogger(__name__)
        self._setup_logging()
        
        # Initialize enhanced retrieval if enabled
        self.enhanced_retrieval = None
        if enable_enhanced_retrieval:
            self.enhanced_retriever = EnhancedRetriever(
                qdrant_store=qdrant_store,
                enable_bm25=enable_bm25,
                enable_cohere_rerank=enable_cohere_rerank
            )
            self.enhanced_retrieval = EnhancedRetrievalIntegration(self.enhanced_retriever)
            self.logger.info("Enhanced retrieval with Cohere reranking initialized")
        else:
            self.logger.info("Using basic vector search (enhanced retrieval disabled)")
        
    def _setup_logging(self):
        """Setup logging configuration"""
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)
    
    async def process_query(
        self,
        query: str,
        session_id: str,
        user_id: Optional[str] = None,
        citation_format: CitationFormat = CitationFormat.APA,
        include_context: bool = True,
        max_sources: int = 5
    ) -> QueryResult:
        """
        Process a query with full context awareness and integration
        
        Args:
            query: The user query
            session_id: Session identifier
            user_id: Optional user identifier
            citation_format: Format for citations
            include_context: Whether to include conversation context
            max_sources: Maximum number of sources to include
            
        Returns:
            QueryResult with response and metadata
        """
        start_time = datetime.now()
        
        try:
            # 1. Initialize query context
            context = await self._prepare_query_context(
                query, session_id, user_id, include_context
            )
            
            # 2. Analyze query characteristics
            query_type, complexity = await self._analyze_query(query, context)
            
            # 3. Generate context-aware query
            enhanced_query = await self._enhance_query_with_context(
                query, context, query_type
            )
            
            # 4. Perform vector search
            search_results = await self._perform_vector_search(
                enhanced_query, context, max_sources
            )
            
            # 5. Attribute sources and generate citations
            attributed_sources = await self._attribute_sources(
                search_results, citation_format
            )
            
            # 6. Generate response with context
            response = await self._generate_contextual_response(
                query, enhanced_query, attributed_sources, context, query_type
            )
            
            # 7. Update conversation context
            await self._update_conversation_context(
                session_id, query, response, context
            )
            
            # 8. Track metadata
            await self._track_query_metadata(
                query, response, attributed_sources, context, query_type, complexity
            )
            
            # 9. Calculate processing time
            processing_time = (datetime.now() - start_time).total_seconds()
            
            # 10. Generate citations
            citations = [
                source.generate_citation(citation_format) 
                for source in attributed_sources
            ]
            
            return QueryResult(
                query=query,
                response=response,
                sources=attributed_sources,
                confidence=self._calculate_confidence(attributed_sources, response),
                query_type=query_type,
                complexity=complexity,
                processing_time=processing_time,
                context_used=include_context,
                citations=citations,
                session_id=session_id,
                metadata={
                    'enhanced_query': enhanced_query,
                    'search_results_count': len(search_results),
                    'user_id': user_id,
                    'citation_format': citation_format.value
                }
            )
            
        except Exception as e:
            self.logger.error(f"Error processing query: {str(e)}")
            raise
    
    async def _prepare_query_context(
        self,
        query: str,
        session_id: str,
        user_id: Optional[str],
        include_context: bool
    ) -> QueryContext:
        """Prepare context for query processing"""
        context = QueryContext(
            session_id=session_id,
            user_id=user_id
        )
        
        if include_context:
            # Get conversation history
            session = await self.conversation_manager.get_session(session_id)
            if session:
                context.conversation_history = session.messages
                context.current_topic = session.current_topic
                context.metadata = session.metadata
        
        return context
    
    async def _analyze_query(
        self,
        query: str,
        context: QueryContext
    ) -> Tuple[QueryType, QueryComplexity]:
        """Analyze query to determine type and complexity"""
        # Determine query type
        query_type = QueryType.SIMPLE
        
        # Check for follow-up indicators
        follow_up_indicators = [
            'what about', 'how about', 'and', 'also', 'additionally',
            'furthermore', 'moreover', 'tell me more', 'elaborate'
        ]
        
        if any(indicator in query.lower() for indicator in follow_up_indicators):
            query_type = QueryType.FOLLOW_UP
        
        # Check for clarification requests
        clarification_indicators = [
            'what do you mean', 'can you explain', 'clarify', 'what is',
            'how does', 'why', 'when', 'where'
        ]
        
        if any(indicator in query.lower() for indicator in clarification_indicators):
            query_type = QueryType.CLARIFICATION
        
        # Check for summary requests
        summary_indicators = [
            'summarize', 'summary', 'overview', 'main points',
            'key findings', 'in short', 'brief'
        ]
        
        if any(indicator in query.lower() for indicator in summary_indicators):
            query_type = QueryType.SUMMARY
        
        # Check for contextual queries
        if context.conversation_history and query_type == QueryType.SIMPLE:
            query_type = QueryType.CONTEXTUAL
        
        # Determine complexity
        complexity = QueryComplexity.LOW
        
        if len(query.split()) > 20:
            complexity = QueryComplexity.HIGH
        elif len(query.split()) > 10:
            complexity = QueryComplexity.MEDIUM
        
        # Increase complexity for certain query types
        if query_type in [QueryType.SUMMARY, QueryType.CONTEXTUAL]:
            complexity = QueryComplexity.HIGH
        
        return query_type, complexity
    
    async def _enhance_query_with_context(
        self,
        query: str,
        context: QueryContext,
        query_type: QueryType
    ) -> str:
        """Enhance query with conversation context"""
        if not context.conversation_history or query_type == QueryType.SIMPLE:
            return query
        
        # Use RAG processor for context-aware query enhancement
        enhanced_query = await self.rag_processor.process_query_with_context(
            query, context.session_id, context.conversation_history
        )
        
        return enhanced_query
    
    async def _perform_vector_search(
        self,
        query: str,
        context: QueryContext,
        max_sources: int
    ) -> List[Dict[str, Any]]:
        """Perform vector search with enhanced retrieval (Cohere reranking + BM25)"""
        try:
            # Use enhanced retrieval if available
            if self.enhanced_retrieval:
                search_results = await self.enhanced_retrieval.perform_enhanced_search(
                    query=query,
                    enhanced_query=query,  # Could be enhanced with context in future
                    max_sources=max_sources,
                    retrieval_params={
                        "similarity_threshold": self.similarity_threshold,
                        "top_k": max_sources * 2,  # Get more candidates for better reranking
                        "dense_k": max_sources * 2,
                        "bm25_k": max_sources,
                        "rerank_top_n": max_sources
                    }
                )
                
                # Add context-based scoring to enhanced results
                for result in search_results:
                    context_score = self._calculate_context_relevance(result, context)
                    result['context_score'] = context_score
                    # Combine Cohere score with context score
                    cohere_score = result.get('retrieval_metadata', {}).get('cohere_rerank_score', result.get('score', 0.0))
                    result['final_score'] = cohere_score * 0.8 + context_score * 0.2
                
                # Sort by final score
                search_results.sort(key=lambda x: x['final_score'], reverse=True)
                
                self.logger.info(f"Enhanced retrieval completed with {len(search_results)} results")
                return search_results
            
            else:
                # Fallback to basic similarity search
                search_results = self.qdrant_store.similarity_search(
                    query,
                    k=max_sources,
                    score_threshold=self.similarity_threshold
                )
                
                # Convert to expected format
                formatted_results = []
                for i, doc in enumerate(search_results):
                    result = {
                        'id': doc.metadata.get('id', f"doc_{i}"),
                        'text': doc.page_content,
                        'score': 1.0 / (i + 1),  # Simple position-based scoring
                        'metadata': doc.metadata,
                        'source_type': doc.metadata.get('file_type', 'document'),
                        'title': doc.metadata.get('file_name', 'Unknown Document'),
                        'authors': doc.metadata.get('authors', []),
                        'publication_date': doc.metadata.get('publication_date'),
                        'url': doc.metadata.get('source', ''),
                        'page_number': doc.metadata.get('page_number'),
                        'section': doc.metadata.get('section_title'),
                        'retrieval_method': 'basic_similarity'
                    }
                    formatted_results.append(result)
                
                # Add context-based scoring
                for result in formatted_results:
                    context_score = self._calculate_context_relevance(result, context)
                    result['context_score'] = context_score
                    result['final_score'] = result.get('score', 0.0) * 0.7 + context_score * 0.3
                
                # Sort by final score
                formatted_results.sort(key=lambda x: x['final_score'], reverse=True)
                
                self.logger.info(f"Basic similarity search completed with {len(formatted_results)} results")
                return formatted_results
            
        except Exception as e:
            self.logger.error(f"Error in vector search: {str(e)}")
            return []
    
    def _calculate_context_relevance(
        self,
        result: Dict[str, Any],
        context: QueryContext
    ) -> float:
        """Calculate relevance score based on context"""
        relevance_score = 0.0
        
        # Check topic relevance
        if context.current_topic:
            result_text = result.get('text', '').lower()
            topic_words = context.current_topic.lower().split()
            
            topic_matches = sum(
                1 for word in topic_words 
                if word in result_text
            )
            
            if topic_matches > 0:
                relevance_score += 0.3 * (topic_matches / len(topic_words))
        
        # Check conversation history relevance
        if context.conversation_history:
            recent_messages = context.conversation_history[-5:]  # Last 5 messages
            recent_text = ' '.join([msg.content for msg in recent_messages]).lower()
            
            result_text = result.get('text', '').lower()
            common_words = set(recent_text.split()) & set(result_text.split())
            
            if common_words:
                relevance_score += 0.2 * min(len(common_words) / 50, 1.0)
        
        return min(relevance_score, 1.0)
    
    async def _attribute_sources(
        self,
        search_results: List[Dict[str, Any]],
        citation_format: CitationFormat
    ) -> List[SourceAttribution]:
        """Attribute sources and prepare citations"""
        attributed_sources = []
        
        for result in search_results:
            # Create source attribution
            source_attribution = SourceAttribution(
                source_id=result.get('id', 'unknown'),
                source_type=result.get('source_type', 'document'),
                title=result.get('title', 'Unknown Document'),
                authors=result.get('authors', []),
                publication_date=result.get('publication_date'),
                url=result.get('url'),
                page_number=result.get('page_number'),
                section=result.get('section'),
                confidence=result.get('final_score', 0.0),
                context_info={
                    'text_snippet': result.get('text', '')[:200],
                    'metadata': result.get('metadata', {}),
                    'vector_score': result.get('score', 0.0),
                    'context_score': result.get('context_score', 0.0)
                }
            )
            
            attributed_sources.append(source_attribution)
        
        # Store attributions
        for attribution in attributed_sources:
            await self.source_attribution_manager.store_attribution(attribution)
        
        return attributed_sources
    
    async def _generate_contextual_response(
        self,
        original_query: str,
        enhanced_query: str,
        sources: List[SourceAttribution],
        context: QueryContext,
        query_type: QueryType
    ) -> str:
        """Generate contextual response using RAG processor"""
        # Prepare source texts
        source_texts = []
        for source in sources:
            text_snippet = source.context_info.get('text_snippet', '')
            if text_snippet:
                source_texts.append(text_snippet)
        
        # Use RAG processor for response generation
        response = await self.rag_processor.generate_response_with_context(
            original_query,
            enhanced_query,
            source_texts,
            context.session_id,
            context.conversation_history
        )
        
        # Add citations to response
        if sources:
            response += "\n\n**Sources:**\n"
            for i, source in enumerate(sources, 1):
                citation = source.generate_citation(CitationFormat.APA)
                response += f"{i}. {citation}\n"
        
        return response
    
    async def _update_conversation_context(
        self,
        session_id: str,
        query: str,
        response: str,
        context: QueryContext
    ):
        """Update conversation context with query and response"""
        # Add user message
        user_message = ConversationMessage(
            role="user",
            content=query,
            message_type=MessageType.QUERY,
            timestamp=datetime.now(timezone.utc)
        )
        
        # Add assistant response
        assistant_message = ConversationMessage(
            role="assistant",
            content=response,
            message_type=MessageType.RESPONSE,
            timestamp=datetime.now(timezone.utc)
        )
        
        # Update session
        await self.conversation_manager.add_message(session_id, user_message)
        await self.conversation_manager.add_message(session_id, assistant_message)
    
    async def _track_query_metadata(
        self,
        query: str,
        response: str,
        sources: List[SourceAttribution],
        context: QueryContext,
        query_type: QueryType,
        complexity: QueryComplexity
    ):
        """Track metadata for query processing"""
        metadata_entry = {
            'query': query,
            'response_length': len(response),
            'sources_count': len(sources),
            'query_type': query_type.value,
            'complexity': complexity.value,
            'session_id': context.session_id,
            'user_id': context.user_id,
            'has_context': bool(context.conversation_history),
            'timestamp': datetime.now(timezone.utc).isoformat()
        }
        
        await self.metadata_tracker.track_metadata(
            'query_processing',
            MetadataType.PERFORMANCE,
            metadata_entry
        )
    
    def _calculate_confidence(
        self,
        sources: List[SourceAttribution],
        response: str
    ) -> float:
        """Calculate confidence score for the response"""
        if not sources:
            return 0.0
        
        # Average source confidence
        avg_source_confidence = sum(source.confidence for source in sources) / len(sources)
        
        # Response length factor (longer responses might be more comprehensive)
        length_factor = min(len(response) / 1000, 1.0)
        
        # Source diversity factor
        source_types = set(source.source_type for source in sources)
        diversity_factor = min(len(source_types) / 3, 1.0)
        
        # Calculate final confidence
        confidence = (
            avg_source_confidence * 0.6 +
            length_factor * 0.2 +
            diversity_factor * 0.2
        )
        
        return min(confidence, 1.0)
    
    async def get_session_summary(self, session_id: str) -> Dict[str, Any]:
        """Get summary of a conversation session"""
        session = await self.conversation_manager.get_session(session_id)
        if not session:
            return {}
        
        return {
            'session_id': session_id,
            'message_count': len(session.messages),
            'current_topic': session.current_topic,
            'created_at': session.created_at.isoformat(),
            'last_activity': session.last_activity.isoformat() if session.last_activity else None,
            'metadata': session.metadata
        }
    
    async def clear_session(self, session_id: str):
        """Clear a conversation session"""
        await self.conversation_manager.clear_session(session_id)
    
    async def get_query_history(
        self,
        session_id: str,
        limit: int = 50
    ) -> List[Dict[str, Any]]:
        """Get query history for a session"""
        session = await self.conversation_manager.get_session(session_id)
        if not session:
            return []
        
        query_history = []
        for message in session.messages[-limit:]:
            if message.message_type == MessageType.QUERY:
                query_history.append({
                    'query': message.content,
                    'timestamp': message.timestamp.isoformat(),
                    'metadata': message.metadata
                })
        
        return query_history 