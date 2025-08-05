"""
Response Generator for Context-Aware Query Engine

This module handles response generation, formatting, and citation
integration for the document RAG system.
"""

import asyncio
import logging
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import json

from ..context_management.conversation_context import ConversationMessage, MessageType
from ..processing.source_attribution import SourceAttribution, CitationFormat


class ResponseStyle(Enum):
    """Different response styles"""
    CONCISE = "concise"
    DETAILED = "detailed"
    ACADEMIC = "academic"
    CASUAL = "casual"
    TECHNICAL = "technical"
    SUMMARY = "summary"


class ResponseFormat(Enum):
    """Different response formats"""
    PLAIN_TEXT = "plain_text"
    MARKDOWN = "markdown"
    HTML = "html"
    JSON = "json"
    STRUCTURED = "structured"


@dataclass
class ResponseContext:
    """Context information for response generation"""
    query_intent: str
    query_complexity: str
    conversation_history: List[ConversationMessage] = field(default_factory=list)
    user_preferences: Dict[str, Any] = field(default_factory=dict)
    domain_context: Optional[str] = None
    target_audience: str = "general"
    session_metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GeneratedResponse:
    """Generated response with metadata"""
    content: str
    style: ResponseStyle
    format: ResponseFormat
    confidence: float
    sources_used: List[str] = field(default_factory=list)
    citations: List[str] = field(default_factory=list)
    word_count: int = 0
    reading_time: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class ResponseGenerator:
    """
    Generates contextual responses with proper citations and formatting
    """
    
    def __init__(
        self,
        default_style: ResponseStyle = ResponseStyle.DETAILED,
        default_format: ResponseFormat = ResponseFormat.MARKDOWN,
        max_response_length: int = 2000,
        citation_style: CitationFormat = CitationFormat.APA
    ):
        self.default_style = default_style
        self.default_format = default_format
        self.max_response_length = max_response_length
        self.citation_style = citation_style
        
        self.logger = logging.getLogger(__name__)
        self._setup_logging()
    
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
    
    async def generate_response(
        self,
        query: str,
        sources: List[SourceAttribution],
        context: ResponseContext,
        style: Optional[ResponseStyle] = None,
        format: Optional[ResponseFormat] = None,
        citation_format: Optional[CitationFormat] = None
    ) -> GeneratedResponse:
        """
        Generate a contextual response based on query and sources
        
        Args:
            query: The original query
            sources: List of source attributions
            context: Response context information
            style: Response style (optional)
            format: Response format (optional)
            citation_format: Citation format (optional)
            
        Returns:
            GeneratedResponse with formatted content and citations
        """
        try:
            # Use defaults if not specified
            response_style = style or self.default_style
            response_format = format or self.default_format
            cite_format = citation_format or self.citation_style
            
            # 1. Analyze sources and extract relevant content
            relevant_content = self._extract_relevant_content(query, sources)
            
            # 2. Generate base response
            base_response = await self._generate_base_response(
                query, relevant_content, context, response_style
            )
            
            # 3. Add citations
            response_with_citations = self._add_citations(
                base_response, sources, cite_format
            )
            
            # 4. Format response
            formatted_response = self._format_response(
                response_with_citations, response_format
            )
            
            # 5. Calculate confidence
            confidence = self._calculate_response_confidence(
                query, formatted_response, sources
            )
            
            # 6. Generate metadata
            word_count = len(formatted_response.split())
            reading_time = self._calculate_reading_time(word_count)
            
            # 7. Create citations list
            citations = [
                source.generate_citation(cite_format)
                for source in sources
            ]
            
            return GeneratedResponse(
                content=formatted_response,
                style=response_style,
                format=response_format,
                confidence=confidence,
                sources_used=[source.source_id for source in sources],
                citations=citations,
                word_count=word_count,
                reading_time=reading_time,
                metadata={
                    'query': query,
                    'sources_count': len(sources),
                    'context_intent': context.query_intent,
                    'context_complexity': context.query_complexity,
                    'generation_timestamp': datetime.now(timezone.utc).isoformat()
                }
            )
            
        except Exception as e:
            self.logger.error(f"Error generating response: {str(e)}")
            raise
    
    def _extract_relevant_content(
        self,
        query: str,
        sources: List[SourceAttribution]
    ) -> List[Dict[str, Any]]:
        """Extract relevant content from sources"""
        relevant_content = []
        
        for source in sources:
            # Extract text snippet from context_info
            text_snippet = source.context_info.get('text_snippet', '')
            
            if text_snippet:
                content_item = {
                    'text': text_snippet,
                    'source_id': source.source_id,
                    'source_type': source.source_type,
                    'title': source.title,
                    'confidence': source.confidence,
                    'relevance_score': self._calculate_relevance_score(
                        query, text_snippet
                    )
                }
                relevant_content.append(content_item)
        
        # Sort by relevance score
        relevant_content.sort(key=lambda x: x['relevance_score'], reverse=True)
        
        return relevant_content
    
    def _calculate_relevance_score(self, query: str, text: str) -> float:
        """Calculate relevance score between query and text"""
        query_words = set(query.lower().split())
        text_words = set(text.lower().split())
        
        # Calculate word overlap
        overlap = len(query_words.intersection(text_words))
        total_words = len(query_words.union(text_words))
        
        if total_words == 0:
            return 0.0
        
        return overlap / total_words
    
    async def _generate_base_response(
        self,
        query: str,
        relevant_content: List[Dict[str, Any]],
        context: ResponseContext,
        style: ResponseStyle
    ) -> str:
        """Generate base response content"""
        if not relevant_content:
            return "I couldn't find relevant information to answer your query."
        
        # Start building response
        response_parts = []
        
        # Add introduction based on query intent
        intro = self._generate_introduction(query, context)
        if intro:
            response_parts.append(intro)
        
        # Add main content
        main_content = self._generate_main_content(
            query, relevant_content, context, style
        )
        response_parts.append(main_content)
        
        # Add conclusion if appropriate
        conclusion = self._generate_conclusion(query, context, style)
        if conclusion:
            response_parts.append(conclusion)
        
        return "\n\n".join(response_parts)
    
    def _generate_introduction(
        self,
        query: str,
        context: ResponseContext
    ) -> Optional[str]:
        """Generate introduction based on query and context"""
        if context.query_intent == "question":
            return f"Based on the available information, here's what I found regarding your question:"
        elif context.query_intent == "summary":
            return f"Here's a summary of the key information:"
        elif context.query_intent == "comparison":
            return f"Here's a comparison based on the available sources:"
        elif context.query_intent == "definition":
            return f"Here's the definition and explanation:"
        else:
            return None
    
    def _generate_main_content(
        self,
        query: str,
        relevant_content: List[Dict[str, Any]],
        context: ResponseContext,
        style: ResponseStyle
    ) -> str:
        """Generate main content of the response"""
        if not relevant_content:
            return "No relevant information found."
        
        # Different approaches based on style
        if style == ResponseStyle.CONCISE:
            return self._generate_concise_content(relevant_content)
        elif style == ResponseStyle.DETAILED:
            return self._generate_detailed_content(relevant_content)
        elif style == ResponseStyle.ACADEMIC:
            return self._generate_academic_content(relevant_content)
        elif style == ResponseStyle.SUMMARY:
            return self._generate_summary_content(relevant_content)
        else:
            return self._generate_detailed_content(relevant_content)
    
    def _generate_concise_content(self, relevant_content: List[Dict[str, Any]]) -> str:
        """Generate concise content"""
        # Use only the most relevant content
        top_content = relevant_content[:2]
        
        content_parts = []
        for item in top_content:
            # Extract key sentences
            text = item['text']
            sentences = text.split('. ')
            
            # Take first 2 sentences
            key_sentences = sentences[:2]
            content_parts.append('. '.join(key_sentences))
        
        return '. '.join(content_parts)
    
    def _generate_detailed_content(self, relevant_content: List[Dict[str, Any]]) -> str:
        """Generate detailed content"""
        content_parts = []
        
        for i, item in enumerate(relevant_content[:5]):  # Use up to 5 sources
            text = item['text']
            
            # Add source context
            source_intro = f"According to {item['title']}:"
            content_parts.append(f"{source_intro} {text}")
        
        return "\n\n".join(content_parts)
    
    def _generate_academic_content(self, relevant_content: List[Dict[str, Any]]) -> str:
        """Generate academic-style content"""
        content_parts = []
        
        for i, item in enumerate(relevant_content[:5]):
            text = item['text']
            
            # Add formal reference
            source_ref = f"[{i+1}]"
            content_parts.append(f"{text} {source_ref}")
        
        return " ".join(content_parts)
    
    def _generate_summary_content(self, relevant_content: List[Dict[str, Any]]) -> str:
        """Generate summary content"""
        all_text = " ".join([item['text'] for item in relevant_content])
        
        # Simple extractive summarization
        sentences = all_text.split('. ')
        
        # Score sentences by word frequency
        word_freq = {}
        for sentence in sentences:
            words = sentence.lower().split()
            for word in words:
                if len(word) > 3:  # Skip short words
                    word_freq[word] = word_freq.get(word, 0) + 1
        
        # Score sentences
        sentence_scores = {}
        for i, sentence in enumerate(sentences):
            words = sentence.lower().split()
            score = sum(word_freq.get(word, 0) for word in words)
            sentence_scores[i] = score
        
        # Get top sentences
        top_sentences = sorted(
            sentence_scores.items(), 
            key=lambda x: x[1], 
            reverse=True
        )[:3]
        
        # Sort by original order
        top_sentences.sort(key=lambda x: x[0])
        
        summary_sentences = [sentences[i] for i, _ in top_sentences]
        return '. '.join(summary_sentences)
    
    def _generate_conclusion(
        self,
        query: str,
        context: ResponseContext,
        style: ResponseStyle
    ) -> Optional[str]:
        """Generate conclusion based on context"""
        if style == ResponseStyle.ACADEMIC:
            return "These findings provide insights into the queried topic based on the available sources."
        elif context.query_intent == "summary":
            return "This summary captures the key points from the available information."
        elif context.query_intent == "comparison":
            return "This comparison is based on the information available in the sources."
        else:
            return None
    
    def _add_citations(
        self,
        response: str,
        sources: List[SourceAttribution],
        citation_format: CitationFormat
    ) -> str:
        """Add citations to the response"""
        if not sources:
            return response
        
        # Add citations section
        citations_section = "\n\n**References:**\n"
        
        for i, source in enumerate(sources, 1):
            citation = source.generate_citation(citation_format)
            citations_section += f"{i}. {citation}\n"
        
        return response + citations_section
    
    def _format_response(
        self,
        response: str,
        format: ResponseFormat
    ) -> str:
        """Format the response according to the specified format"""
        if format == ResponseFormat.PLAIN_TEXT:
            # Remove markdown formatting
            formatted = response.replace('**', '').replace('*', '')
            return formatted
        
        elif format == ResponseFormat.MARKDOWN:
            return response
        
        elif format == ResponseFormat.HTML:
            # Convert markdown to HTML (simplified)
            html_response = response.replace('**', '<strong>').replace('**', '</strong>')
            html_response = html_response.replace('*', '<em>').replace('*', '</em>')
            html_response = html_response.replace('\n', '<br>')
            return html_response
        
        elif format == ResponseFormat.JSON:
            # Structure as JSON
            return json.dumps({
                'response': response,
                'format': 'json',
                'timestamp': datetime.now(timezone.utc).isoformat()
            }, indent=2)
        
        elif format == ResponseFormat.STRUCTURED:
            # Create structured format
            parts = response.split('\n\n')
            structured = {
                'main_content': parts[0] if parts else response,
                'supporting_content': parts[1:-1] if len(parts) > 2 else [],
                'references': parts[-1] if len(parts) > 1 and 'References:' in parts[-1] else None
            }
            return json.dumps(structured, indent=2)
        
        else:
            return response
    
    def _calculate_response_confidence(
        self,
        query: str,
        response: str,
        sources: List[SourceAttribution]
    ) -> float:
        """Calculate confidence score for the response"""
        if not sources:
            return 0.0
        
        factors = []
        
        # Source confidence
        avg_source_confidence = sum(s.confidence for s in sources) / len(sources)
        factors.append(avg_source_confidence)
        
        # Response completeness
        response_length = len(response.split())
        completeness_score = min(response_length / 200, 1.0)  # Normalize to 200 words
        factors.append(completeness_score)
        
        # Source diversity
        source_types = set(s.source_type for s in sources)
        diversity_score = min(len(source_types) / 3, 1.0)
        factors.append(diversity_score)
        
        # Query-response relevance
        query_words = set(query.lower().split())
        response_words = set(response.lower().split())
        relevance_score = len(query_words.intersection(response_words)) / len(query_words)
        factors.append(relevance_score)
        
        return sum(factors) / len(factors)
    
    def _calculate_reading_time(self, word_count: int) -> float:
        """Calculate estimated reading time in minutes"""
        # Average reading speed is about 200-250 words per minute
        return word_count / 225.0
    
    async def generate_follow_up_suggestions(
        self,
        query: str,
        response: str,
        sources: List[SourceAttribution],
        context: ResponseContext
    ) -> List[str]:
        """Generate follow-up question suggestions"""
        suggestions = []
        
        # Based on query intent
        if context.query_intent == "definition":
            suggestions.extend([
                "Can you provide more examples?",
                "What are the practical applications?",
                "How does this relate to other concepts?"
            ])
        elif context.query_intent == "summary":
            suggestions.extend([
                "Can you elaborate on specific points?",
                "What are the key takeaways?",
                "Are there any contradictory findings?"
            ])
        elif context.query_intent == "comparison":
            suggestions.extend([
                "Which option is better for specific use cases?",
                "What are the pros and cons?",
                "Are there other alternatives to consider?"
            ])
        
        # Based on sources
        if sources:
            source_types = set(s.source_type for s in sources)
            if 'academic' in source_types:
                suggestions.append("Are there any recent studies on this topic?")
            if 'news' in source_types:
                suggestions.append("What are the latest developments?")
        
        return suggestions[:5]  # Return top 5 suggestions
    
    def customize_response_style(
        self,
        user_preferences: Dict[str, Any]
    ) -> Tuple[ResponseStyle, ResponseFormat]:
        """Customize response style based on user preferences"""
        style = self.default_style
        format = self.default_format
        
        # Check user preferences
        if user_preferences.get('response_style'):
            try:
                style = ResponseStyle(user_preferences['response_style'])
            except ValueError:
                self.logger.warning(f"Invalid response style: {user_preferences['response_style']}")
        
        if user_preferences.get('response_format'):
            try:
                format = ResponseFormat(user_preferences['response_format'])
            except ValueError:
                self.logger.warning(f"Invalid response format: {user_preferences['response_format']}")
        
        # Adjust based on other preferences
        if user_preferences.get('technical_level') == 'high':
            style = ResponseStyle.TECHNICAL
        elif user_preferences.get('technical_level') == 'low':
            style = ResponseStyle.CASUAL
        
        if user_preferences.get('detail_level') == 'brief':
            style = ResponseStyle.CONCISE
        elif user_preferences.get('detail_level') == 'comprehensive':
            style = ResponseStyle.DETAILED
        
        return style, format 