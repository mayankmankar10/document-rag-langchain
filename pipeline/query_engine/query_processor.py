"""
Query Processor for Context-Aware Query Engine

This module handles query parsing, preprocessing, enhancement,
and optimization for the document RAG system.
"""

import re
import logging
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum

from ..context_management.conversation_context import ConversationMessage, MessageType


class QueryIntent(Enum):
    """Detected intents for queries"""
    SEARCH = "search"
    QUESTION = "question"
    SUMMARY = "summary"
    COMPARISON = "comparison"
    DEFINITION = "definition"
    EXPLANATION = "explanation"
    RECOMMENDATION = "recommendation"
    ANALYSIS = "analysis"


@dataclass
class QueryFeatures:
    """Features extracted from a query"""
    intent: QueryIntent
    entities: List[str] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)
    question_type: Optional[str] = None
    temporal_references: List[str] = field(default_factory=list)
    sentiment: str = "neutral"
    complexity_score: float = 0.0
    ambiguity_score: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EnhancedQuery:
    """Enhanced query with additional context and features"""
    original_query: str
    processed_query: str
    enhanced_query: str
    features: QueryFeatures
    context_added: bool = False
    expansion_terms: List[str] = field(default_factory=list)
    filters: Dict[str, Any] = field(default_factory=dict)
    boost_terms: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class QueryProcessor:
    """
    Processes and enhances queries for better retrieval performance
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self._setup_logging()
        
        # Initialize pattern matchers
        self._init_patterns()
        
        # Stop words for filtering
        self.stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have',
            'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should',
            'may', 'might', 'can', 'must', 'shall', 'this', 'that', 'these', 'those'
        }
    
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
    
    def _init_patterns(self):
        """Initialize regex patterns for query analysis"""
        # Intent patterns
        self.intent_patterns = {
            QueryIntent.QUESTION: [
                r'\b(what|who|when|where|why|how|which)\b',
                r'\?',
                r'\b(can you|could you|please)\b'
            ],
            QueryIntent.SUMMARY: [
                r'\b(summary|summarize|overview|brief|outline)\b',
                r'\b(main points|key findings|highlights)\b'
            ],
            QueryIntent.COMPARISON: [
                r'\b(compare|comparison|versus|vs|difference|differences)\b',
                r'\b(better|worse|similar|different)\b'
            ],
            QueryIntent.DEFINITION: [
                r'\b(what is|define|definition|meaning|means)\b',
                r'\b(explain what|tell me about)\b'
            ],
            QueryIntent.EXPLANATION: [
                r'\b(explain|how does|why does|how to|process)\b',
                r'\b(step by step|walk through|guide)\b'
            ],
            QueryIntent.RECOMMENDATION: [
                r'\b(recommend|suggestion|advice|best|should|ought)\b',
                r'\b(which one|what would you|what do you think)\b'
            ],
            QueryIntent.ANALYSIS: [
                r'\b(analyze|analysis|examine|evaluate|assess)\b',
                r'\b(pros and cons|advantages|disadvantages)\b'
            ]
        }
        
        # Question type patterns
        self.question_patterns = {
            'what': r'\bwhat\b',
            'who': r'\bwho\b',
            'when': r'\bwhen\b',
            'where': r'\bwhere\b',
            'why': r'\bwhy\b',
            'how': r'\bhow\b',
            'which': r'\bwhich\b'
        }
        
        # Temporal patterns
        self.temporal_patterns = [
            r'\b(today|yesterday|tomorrow|now|currently|recent|latest)\b',
            r'\b(last|next|past|future|before|after|since|until)\b',
            r'\b(year|month|week|day|hour|minute|second)\b',
            r'\b(20\d{2}|19\d{2})\b',  # Years
            r'\b(january|february|march|april|may|june|july|august|september|october|november|december)\b'
        ]
    
    async def process_query(
        self,
        query: str,
        conversation_history: Optional[List[ConversationMessage]] = None,
        user_preferences: Optional[Dict[str, Any]] = None
    ) -> EnhancedQuery:
        """
        Process and enhance a query for better retrieval
        
        Args:
            query: The original query
            conversation_history: Optional conversation context
            user_preferences: Optional user preferences
            
        Returns:
            EnhancedQuery with processed information
        """
        try:
            # 1. Clean and preprocess the query
            processed_query = self._preprocess_query(query)
            
            # 2. Extract features
            features = self._extract_features(processed_query)
            
            # 3. Enhance with context
            enhanced_query, context_added = await self._enhance_with_context(
                processed_query, conversation_history, features
            )
            
            # 4. Generate expansion terms
            expansion_terms = self._generate_expansion_terms(
                enhanced_query, features
            )
            
            # 5. Create filters and boosts
            filters = self._create_filters(features, user_preferences)
            boost_terms = self._create_boost_terms(features)
            
            return EnhancedQuery(
                original_query=query,
                processed_query=processed_query,
                enhanced_query=enhanced_query,
                features=features,
                context_added=context_added,
                expansion_terms=expansion_terms,
                filters=filters,
                boost_terms=boost_terms,
                metadata={
                    'processing_timestamp': datetime.now(timezone.utc).isoformat(),
                    'has_conversation_history': bool(conversation_history),
                    'has_user_preferences': bool(user_preferences)
                }
            )
            
        except Exception as e:
            self.logger.error(f"Error processing query: {str(e)}")
            raise
    
    def _preprocess_query(self, query: str) -> str:
        """Clean and preprocess the query"""
        # Remove extra whitespace
        query = re.sub(r'\s+', ' ', query.strip())
        
        # Handle special characters
        query = re.sub(r'[^\w\s\?\!\.\,\;\:\-\(\)\"\']+', ' ', query)
        
        # Normalize case for processing (keep original case for some features)
        processed_query = query.lower()
        
        return processed_query
    
    def _extract_features(self, query: str) -> QueryFeatures:
        """Extract features from the query"""
        # Detect intent
        intent = self._detect_intent(query)
        
        # Extract entities (simple approach - can be enhanced with NER)
        entities = self._extract_entities(query)
        
        # Extract keywords
        keywords = self._extract_keywords(query)
        
        # Detect question type
        question_type = self._detect_question_type(query)
        
        # Extract temporal references
        temporal_references = self._extract_temporal_references(query)
        
        # Calculate complexity
        complexity_score = self._calculate_complexity(query)
        
        # Calculate ambiguity
        ambiguity_score = self._calculate_ambiguity(query)
        
        # Simple sentiment analysis
        sentiment = self._analyze_sentiment(query)
        
        return QueryFeatures(
            intent=intent,
            entities=entities,
            keywords=keywords,
            question_type=question_type,
            temporal_references=temporal_references,
            sentiment=sentiment,
            complexity_score=complexity_score,
            ambiguity_score=ambiguity_score,
            metadata={
                'word_count': len(query.split()),
                'char_count': len(query),
                'has_punctuation': bool(re.search(r'[^\w\s]', query))
            }
        )
    
    def _detect_intent(self, query: str) -> QueryIntent:
        """Detect the intent of the query"""
        for intent, patterns in self.intent_patterns.items():
            for pattern in patterns:
                if re.search(pattern, query, re.IGNORECASE):
                    return intent
        
        # Default to search intent
        return QueryIntent.SEARCH
    
    def _extract_entities(self, query: str) -> List[str]:
        """Extract entities from the query (simple implementation)"""
        entities = []
        
        # Extract quoted phrases
        quoted_phrases = re.findall(r'"([^"]*)"', query)
        entities.extend(quoted_phrases)
        
        # Extract capitalized words (potential proper nouns)
        capitalized_words = re.findall(r'\b[A-Z][a-zA-Z]+\b', query)
        entities.extend(capitalized_words)
        
        # Extract potential acronyms
        acronyms = re.findall(r'\b[A-Z]{2,}\b', query)
        entities.extend(acronyms)
        
        return list(set(entities))  # Remove duplicates
    
    def _extract_keywords(self, query: str) -> List[str]:
        """Extract keywords from the query"""
        # Split into words
        words = re.findall(r'\b\w+\b', query.lower())
        
        # Filter out stop words
        keywords = [word for word in words if word not in self.stop_words]
        
        # Filter out very short words
        keywords = [word for word in keywords if len(word) > 2]
        
        return keywords
    
    def _detect_question_type(self, query: str) -> Optional[str]:
        """Detect the type of question"""
        for q_type, pattern in self.question_patterns.items():
            if re.search(pattern, query, re.IGNORECASE):
                return q_type
        
        return None
    
    def _extract_temporal_references(self, query: str) -> List[str]:
        """Extract temporal references from the query"""
        temporal_refs = []
        
        for pattern in self.temporal_patterns:
            matches = re.findall(pattern, query, re.IGNORECASE)
            temporal_refs.extend(matches)
        
        return list(set(temporal_refs))
    
    def _calculate_complexity(self, query: str) -> float:
        """Calculate complexity score of the query"""
        factors = []
        
        # Word count factor
        word_count = len(query.split())
        factors.append(min(word_count / 20, 1.0))
        
        # Nested structure factor
        nested_structure = query.count('(') + query.count('[') + query.count('{')
        factors.append(min(nested_structure / 3, 1.0))
        
        # Question complexity
        question_words = ['what', 'how', 'why', 'when', 'where', 'which', 'who']
        question_count = sum(1 for word in question_words if word in query.lower())
        factors.append(min(question_count / 3, 1.0))
        
        # Conjunction complexity
        conjunctions = ['and', 'or', 'but', 'however', 'therefore', 'furthermore']
        conjunction_count = sum(1 for conj in conjunctions if conj in query.lower())
        factors.append(min(conjunction_count / 2, 1.0))
        
        return sum(factors) / len(factors)
    
    def _calculate_ambiguity(self, query: str) -> float:
        """Calculate ambiguity score of the query"""
        factors = []
        
        # Pronoun usage
        pronouns = ['it', 'this', 'that', 'these', 'those', 'they', 'them']
        pronoun_count = sum(1 for pronoun in pronouns if pronoun in query.lower())
        factors.append(min(pronoun_count / 3, 1.0))
        
        # Vague terms
        vague_terms = ['thing', 'stuff', 'something', 'anything', 'everything']
        vague_count = sum(1 for term in vague_terms if term in query.lower())
        factors.append(min(vague_count / 2, 1.0))
        
        # Multiple possible interpretations
        ambiguous_words = ['bank', 'bark', 'bat', 'bow', 'fair', 'kind', 'light', 'match']
        ambiguous_count = sum(1 for word in ambiguous_words if word in query.lower())
        factors.append(min(ambiguous_count / 2, 1.0))
        
        return sum(factors) / len(factors) if factors else 0.0
    
    def _analyze_sentiment(self, query: str) -> str:
        """Simple sentiment analysis"""
        positive_words = ['good', 'great', 'excellent', 'amazing', 'wonderful', 'best', 'love', 'like']
        negative_words = ['bad', 'terrible', 'awful', 'worst', 'hate', 'dislike', 'problem', 'issue']
        
        positive_count = sum(1 for word in positive_words if word in query.lower())
        negative_count = sum(1 for word in negative_words if word in query.lower())
        
        if positive_count > negative_count:
            return "positive"
        elif negative_count > positive_count:
            return "negative"
        else:
            return "neutral"
    
    async def _enhance_with_context(
        self,
        query: str,
        conversation_history: Optional[List[ConversationMessage]],
        features: QueryFeatures
    ) -> Tuple[str, bool]:
        """Enhance query with conversation context"""
        if not conversation_history:
            return query, False
        
        enhanced_query = query
        context_added = False
        
        # Get recent context
        recent_messages = conversation_history[-5:]  # Last 5 messages
        
        # Handle pronoun resolution
        if features.ambiguity_score > 0.3:
            enhanced_query = self._resolve_pronouns(enhanced_query, recent_messages)
            context_added = True
        
        # Add context for follow-up questions
        if features.intent == QueryIntent.QUESTION and len(recent_messages) > 0:
            last_topic = self._extract_topic_from_messages(recent_messages)
            if last_topic:
                enhanced_query = f"{enhanced_query} (in context of {last_topic})"
                context_added = True
        
        # Handle implicit references
        if self._has_implicit_references(enhanced_query):
            context_terms = self._extract_context_terms(recent_messages)
            if context_terms:
                enhanced_query += f" {' '.join(context_terms)}"
                context_added = True
        
        return enhanced_query, context_added
    
    def _resolve_pronouns(
        self,
        query: str,
        recent_messages: List[ConversationMessage]
    ) -> str:
        """Simple pronoun resolution"""
        # This is a simplified implementation
        # In production, you'd use more sophisticated NLP techniques
        
        enhanced_query = query
        
        # Extract entities from recent messages
        entities = []
        for message in recent_messages:
            message_entities = self._extract_entities(message.content)
            entities.extend(message_entities)
        
        # Replace pronouns with most recent relevant entity
        if entities:
            pronouns = ['it', 'this', 'that']
            for pronoun in pronouns:
                if pronoun in enhanced_query.lower():
                    # Use the most recent entity
                    enhanced_query = enhanced_query.replace(
                        pronoun, entities[-1], 1
                    )
        
        return enhanced_query
    
    def _extract_topic_from_messages(
        self,
        messages: List[ConversationMessage]
    ) -> Optional[str]:
        """Extract main topic from recent messages"""
        # Combine recent message content
        recent_content = ' '.join([msg.content for msg in messages])
        
        # Extract keywords
        keywords = self._extract_keywords(recent_content)
        
        # Find most frequent keywords
        keyword_counts = {}
        for keyword in keywords:
            keyword_counts[keyword] = keyword_counts.get(keyword, 0) + 1
        
        if keyword_counts:
            # Return the most frequent keyword as topic
            return max(keyword_counts, key=keyword_counts.get)
        
        return None
    
    def _has_implicit_references(self, query: str) -> bool:
        """Check if query has implicit references"""
        implicit_indicators = [
            'also', 'additionally', 'furthermore', 'moreover',
            'similarly', 'likewise', 'in addition', 'as well'
        ]
        
        return any(indicator in query.lower() for indicator in implicit_indicators)
    
    def _extract_context_terms(
        self,
        messages: List[ConversationMessage]
    ) -> List[str]:
        """Extract relevant context terms from messages"""
        context_terms = []
        
        for message in messages:
            # Extract entities and keywords
            entities = self._extract_entities(message.content)
            keywords = self._extract_keywords(message.content)
            
            # Combine and filter
            terms = entities + keywords
            # Take only the most relevant terms
            context_terms.extend(terms[:3])
        
        return list(set(context_terms))[:5]  # Limit to 5 terms
    
    def _generate_expansion_terms(
        self,
        query: str,
        features: QueryFeatures
    ) -> List[str]:
        """Generate expansion terms for query"""
        expansion_terms = []
        
        # Add synonyms for keywords (simplified)
        synonym_map = {
            'car': ['automobile', 'vehicle'],
            'house': ['home', 'residence'],
            'buy': ['purchase', 'acquire'],
            'sell': ['sale', 'dispose'],
            'good': ['excellent', 'great'],
            'bad': ['poor', 'terrible']
        }
        
        for keyword in features.keywords:
            if keyword in synonym_map:
                expansion_terms.extend(synonym_map[keyword])
        
        return expansion_terms
    
    def _create_filters(
        self,
        features: QueryFeatures,
        user_preferences: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Create filters based on query features and user preferences"""
        filters = {}
        
        # Date filters for temporal queries
        if features.temporal_references:
            filters['temporal'] = features.temporal_references
        
        # Source type filters based on intent
        if features.intent == QueryIntent.DEFINITION:
            filters['source_types'] = ['reference', 'encyclopedia']
        elif features.intent == QueryIntent.ANALYSIS:
            filters['source_types'] = ['academic', 'report']
        
        # User preference filters
        if user_preferences:
            if 'preferred_sources' in user_preferences:
                filters['preferred_sources'] = user_preferences['preferred_sources']
            if 'language' in user_preferences:
                filters['language'] = user_preferences['language']
        
        return filters
    
    def _create_boost_terms(self, features: QueryFeatures) -> List[str]:
        """Create boost terms based on query features"""
        boost_terms = []
        
        # Boost entities
        boost_terms.extend(features.entities)
        
        # Boost based on intent
        if features.intent == QueryIntent.DEFINITION:
            boost_terms.extend(['definition', 'meaning', 'explanation'])
        elif features.intent == QueryIntent.SUMMARY:
            boost_terms.extend(['summary', 'overview', 'conclusion'])
        elif features.intent == QueryIntent.ANALYSIS:
            boost_terms.extend(['analysis', 'evaluation', 'assessment'])
        
        return boost_terms
    
    def get_query_statistics(self, query: str) -> Dict[str, Any]:
        """Get statistical information about a query"""
        features = self._extract_features(query)
        
        return {
            'word_count': len(query.split()),
            'character_count': len(query),
            'keyword_count': len(features.keywords),
            'entity_count': len(features.entities),
            'intent': features.intent.value,
            'complexity_score': features.complexity_score,
            'ambiguity_score': features.ambiguity_score,
            'sentiment': features.sentiment,
            'question_type': features.question_type,
            'has_temporal_references': bool(features.temporal_references),
            'temporal_count': len(features.temporal_references)
        } 