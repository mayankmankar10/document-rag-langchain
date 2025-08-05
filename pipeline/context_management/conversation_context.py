"""
Conversation Context Management System

This module provides comprehensive conversation context management capabilities
including session persistence, conversation history tracking, context threading,
and topic switch detection using Redis as the backend storage.
"""

import sys
import os
import json
import redis
import uuid
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from enum import Enum
import hashlib
import logging

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from pipeline.processing.source_attribution import SourceAttributionManager, CitationFormat

logger = logging.getLogger(__name__)


class MessageType(Enum):
    """Types of messages in conversation"""
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"
    ERROR = "error"


class ContextType(Enum):
    """Types of context switches"""
    CONTINUATION = "continuation"
    TOPIC_SWITCH = "topic_switch"
    CLARIFICATION = "clarification"
    FOLLOW_UP = "follow_up"
    NEW_SESSION = "new_session"


@dataclass
class ConversationMessage:
    """Represents a single message in the conversation"""
    message_id: str
    session_id: str
    message_type: MessageType
    content: str
    timestamp: datetime
    metadata: Dict[str, Any] = None
    source_chunks: List[str] = None
    citations: List[str] = None
    context_type: ContextType = ContextType.CONTINUATION
    parent_message_id: Optional[str] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
        if self.source_chunks is None:
            self.source_chunks = []
        if self.citations is None:
            self.citations = []
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert message to dictionary for storage"""
        return {
            'message_id': self.message_id,
            'session_id': self.session_id,
            'message_type': self.message_type.value,
            'content': self.content,
            'timestamp': self.timestamp.isoformat(),
            'metadata': self.metadata,
            'source_chunks': self.source_chunks,
            'citations': self.citations,
            'context_type': self.context_type.value,
            'parent_message_id': self.parent_message_id
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ConversationMessage':
        """Create message from dictionary"""
        return cls(
            message_id=data['message_id'],
            session_id=data['session_id'],
            message_type=MessageType(data['message_type']),
            content=data['content'],
            timestamp=datetime.fromisoformat(data['timestamp']),
            metadata=data.get('metadata', {}),
            source_chunks=data.get('source_chunks', []),
            citations=data.get('citations', []),
            context_type=ContextType(data.get('context_type', 'continuation')),
            parent_message_id=data.get('parent_message_id')
        )


@dataclass
class ConversationSession:
    """Represents a conversation session"""
    session_id: str
    user_id: Optional[str]
    created_at: datetime
    last_activity: datetime
    session_metadata: Dict[str, Any] = None
    context_summary: str = ""
    topic_keywords: List[str] = None
    message_count: int = 0
    active: bool = True
    
    def __post_init__(self):
        if self.session_metadata is None:
            self.session_metadata = {}
        if self.topic_keywords is None:
            self.topic_keywords = []
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert session to dictionary for storage"""
        return {
            'session_id': self.session_id,
            'user_id': self.user_id,
            'created_at': self.created_at.isoformat(),
            'last_activity': self.last_activity.isoformat(),
            'session_metadata': self.session_metadata,
            'context_summary': self.context_summary,
            'topic_keywords': self.topic_keywords,
            'message_count': self.message_count,
            'active': self.active
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ConversationSession':
        """Create session from dictionary"""
        return cls(
            session_id=data['session_id'],
            user_id=data.get('user_id'),
            created_at=datetime.fromisoformat(data['created_at']),
            last_activity=datetime.fromisoformat(data['last_activity']),
            session_metadata=data.get('session_metadata', {}),
            context_summary=data.get('context_summary', ''),
            topic_keywords=data.get('topic_keywords', []),
            message_count=data.get('message_count', 0),
            active=data.get('active', True)
        )


@dataclass
class ContextSwitchEvent:
    """Represents a context switch event"""
    event_id: str
    session_id: str
    message_id: str
    switch_type: ContextType
    previous_context: str
    new_context: str
    confidence: float
    timestamp: datetime
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class TopicDetector:
    """Detects topic switches in conversation"""
    
    def __init__(self, similarity_threshold: float = 0.7):
        """
        Initialize topic detector
        
        Args:
            similarity_threshold: Threshold for detecting topic switches
        """
        self.similarity_threshold = similarity_threshold
        self.topic_keywords_cache = {}
    
    def extract_keywords(self, text: str) -> List[str]:
        """Extract keywords from text for topic detection"""
        # Simple keyword extraction - in production, use more sophisticated NLP
        import re
        
        # Remove common stop words
        stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with',
            'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had',
            'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'must',
            'can', 'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they',
            'me', 'him', 'her', 'us', 'them', 'my', 'your', 'his', 'her', 'its', 'our', 'their'
        }
        
        # Extract words (simple tokenization)
        words = re.findall(r'\b[a-zA-Z]+\b', text.lower())
        
        # Filter out stop words and short words
        keywords = [word for word in words if word not in stop_words and len(word) > 2]
        
        # Return unique keywords
        return list(set(keywords))
    
    def calculate_topic_similarity(self, keywords1: List[str], keywords2: List[str]) -> float:
        """Calculate similarity between two sets of keywords"""
        if not keywords1 or not keywords2:
            return 0.0
        
        set1 = set(keywords1)
        set2 = set(keywords2)
        
        # Jaccard similarity
        intersection = len(set1 & set2)
        union = len(set1 | set2)
        
        return intersection / union if union > 0 else 0.0
    
    def detect_topic_switch(self, previous_messages: List[ConversationMessage], 
                          current_message: ConversationMessage) -> Tuple[bool, float, str]:
        """
        Detect if there's a topic switch
        
        Args:
            previous_messages: List of previous messages for context
            current_message: Current message to analyze
            
        Returns:
            Tuple of (is_topic_switch, confidence, new_topic_summary)
        """
        if not previous_messages:
            return False, 1.0, "New conversation"
        
        # Extract keywords from current message
        current_keywords = self.extract_keywords(current_message.content)
        
        # Get keywords from recent messages (last 3-5 messages)
        recent_messages = previous_messages[-5:]
        previous_keywords = []
        
        for msg in recent_messages:
            if msg.message_type == MessageType.USER:
                previous_keywords.extend(self.extract_keywords(msg.content))
        
        # Calculate similarity
        similarity = self.calculate_topic_similarity(previous_keywords, current_keywords)
        
        # Detect topic switch
        is_switch = similarity < self.similarity_threshold
        confidence = 1.0 - similarity if is_switch else similarity
        
        # Generate topic summary
        topic_summary = ', '.join(current_keywords[:5]) if current_keywords else "Unknown topic"
        
        return is_switch, confidence, topic_summary


class ConversationContextManager:
    """
    Manages conversation context using Redis for persistence
    """
    
    def __init__(self, redis_host: str = "localhost", redis_port: int = 6379,
                 redis_db: int = 0, redis_password: Optional[str] = None,
                 session_ttl: int = 3600, max_history_length: int = 100):
        """
        Initialize conversation context manager
        
        Args:
            redis_host: Redis server host
            redis_port: Redis server port
            redis_db: Redis database number
            redis_password: Redis password (optional)
            session_ttl: Session time-to-live in seconds
            max_history_length: Maximum number of messages to keep in history
        """
        self.redis_client = redis.Redis(
            host=redis_host,
            port=redis_port,
            db=redis_db,
            password=redis_password,
            decode_responses=True
        )
        
        self.session_ttl = session_ttl
        self.max_history_length = max_history_length
        self.topic_detector = TopicDetector()
        
        # Test Redis connection
        try:
            self.redis_client.ping()
            logger.info("Connected to Redis successfully")
        except redis.ConnectionError:
            logger.error("Failed to connect to Redis")
            raise
    
    def create_session(self, user_id: Optional[str] = None, 
                      session_metadata: Optional[Dict[str, Any]] = None) -> ConversationSession:
        """
        Create a new conversation session
        
        Args:
            user_id: Optional user ID
            session_metadata: Optional metadata for the session
            
        Returns:
            ConversationSession object
        """
        session_id = str(uuid.uuid4())
        now = datetime.utcnow()
        
        session = ConversationSession(
            session_id=session_id,
            user_id=user_id,
            created_at=now,
            last_activity=now,
            session_metadata=session_metadata or {}
        )
        
        # Store session in Redis
        self._store_session(session)
        
        logger.info(f"Created new conversation session: {session_id}")
        return session
    
    def get_session(self, session_id: str) -> Optional[ConversationSession]:
        """
        Get a conversation session
        
        Args:
            session_id: Session ID
            
        Returns:
            ConversationSession object or None if not found
        """
        try:
            session_data = self.redis_client.get(f"session:{session_id}")
            if session_data:
                session_dict = json.loads(session_data)
                return ConversationSession.from_dict(session_dict)
            return None
        except Exception as e:
            logger.error(f"Error getting session {session_id}: {str(e)}")
            return None
    
    def _store_session(self, session: ConversationSession):
        """Store session in Redis"""
        try:
            session_key = f"session:{session.session_id}"
            session_data = json.dumps(session.to_dict())
            self.redis_client.setex(session_key, self.session_ttl, session_data)
        except Exception as e:
            logger.error(f"Error storing session {session.session_id}: {str(e)}")
            raise
    
    def add_message(self, session_id: str, message_type: MessageType, content: str,
                   metadata: Optional[Dict[str, Any]] = None,
                   source_chunks: Optional[List[str]] = None,
                   citations: Optional[List[str]] = None,
                   parent_message_id: Optional[str] = None) -> ConversationMessage:
        """
        Add a message to the conversation
        
        Args:
            session_id: Session ID
            message_type: Type of message
            content: Message content
            metadata: Optional metadata
            source_chunks: Optional source chunk IDs
            citations: Optional citations
            parent_message_id: Optional parent message ID
            
        Returns:
            ConversationMessage object
        """
        # Get or create session
        session = self.get_session(session_id)
        if not session:
            user_id = metadata.get('user_id') if metadata else None
            session = self.create_session(user_id=user_id)
            session_id = session.session_id
        
        # Create message
        message_id = str(uuid.uuid4())
        message = ConversationMessage(
            message_id=message_id,
            session_id=session_id,
            message_type=message_type,
            content=content,
            timestamp=datetime.utcnow(),
            metadata=metadata or {},
            source_chunks=source_chunks or [],
            citations=citations or [],
            parent_message_id=parent_message_id
        )
        
        # Detect topic switch if it's a user message
        if message_type == MessageType.USER:
            previous_messages = self.get_conversation_history(session_id)
            is_switch, confidence, topic_summary = self.topic_detector.detect_topic_switch(
                previous_messages, message
            )
            
            if is_switch:
                message.context_type = ContextType.TOPIC_SWITCH
                
                # Create context switch event
                self._create_context_switch_event(
                    session_id, message_id, ContextType.TOPIC_SWITCH,
                    session.context_summary, topic_summary, confidence
                )
                
                # Update session context summary
                session.context_summary = topic_summary
                session.topic_keywords = self.topic_detector.extract_keywords(content)
        
        # Store message
        self._store_message(message)
        
        # Update session
        session.last_activity = datetime.utcnow()
        session.message_count += 1
        self._store_session(session)
        
        # Maintain history length
        self._maintain_history_length(session_id)
        
        logger.info(f"Added message {message_id} to session {session_id}")
        return message
    
    def _store_message(self, message: ConversationMessage):
        """Store message in Redis"""
        try:
            message_key = f"message:{message.session_id}:{message.message_id}"
            message_data = json.dumps(message.to_dict())
            self.redis_client.setex(message_key, self.session_ttl, message_data)
            
            # Add to session message list
            list_key = f"messages:{message.session_id}"
            self.redis_client.lpush(list_key, message.message_id)
            self.redis_client.expire(list_key, self.session_ttl)
            
        except Exception as e:
            logger.error(f"Error storing message {message.message_id}: {str(e)}")
            raise
    
    def _create_context_switch_event(self, session_id: str, message_id: str,
                                   switch_type: ContextType, previous_context: str,
                                   new_context: str, confidence: float):
        """Create a context switch event"""
        event_id = str(uuid.uuid4())
        event = ContextSwitchEvent(
            event_id=event_id,
            session_id=session_id,
            message_id=message_id,
            switch_type=switch_type,
            previous_context=previous_context,
            new_context=new_context,
            confidence=confidence,
            timestamp=datetime.utcnow()
        )
        
        # Store event
        try:
            event_key = f"context_switch:{session_id}:{event_id}"
            event_data = json.dumps(asdict(event))
            self.redis_client.setex(event_key, self.session_ttl, event_data)
            
            # Add to session events list
            events_key = f"context_switches:{session_id}"
            self.redis_client.lpush(events_key, event_id)
            self.redis_client.expire(events_key, self.session_ttl)
            
        except Exception as e:
            logger.error(f"Error storing context switch event: {str(e)}")
    
    def get_conversation_history(self, session_id: str, limit: Optional[int] = None) -> List[ConversationMessage]:
        """
        Get conversation history for a session
        
        Args:
            session_id: Session ID
            limit: Optional limit on number of messages
            
        Returns:
            List of ConversationMessage objects
        """
        try:
            list_key = f"messages:{session_id}"
            message_ids = self.redis_client.lrange(list_key, 0, limit - 1 if limit else -1)
            
            messages = []
            for message_id in reversed(message_ids):  # Reverse to get chronological order
                message_key = f"message:{session_id}:{message_id}"
                message_data = self.redis_client.get(message_key)
                if message_data:
                    message_dict = json.loads(message_data)
                    messages.append(ConversationMessage.from_dict(message_dict))
            
            return messages
            
        except Exception as e:
            logger.error(f"Error getting conversation history for {session_id}: {str(e)}")
            return []
    
    def _maintain_history_length(self, session_id: str):
        """Maintain maximum history length"""
        try:
            list_key = f"messages:{session_id}"
            current_length = self.redis_client.llen(list_key)
            
            if current_length > self.max_history_length:
                # Remove oldest messages
                excess_count = current_length - self.max_history_length
                for _ in range(excess_count):
                    oldest_message_id = self.redis_client.rpop(list_key)
                    if oldest_message_id:
                        # Remove the message itself
                        message_key = f"message:{session_id}:{oldest_message_id}"
                        self.redis_client.delete(message_key)
                        
        except Exception as e:
            logger.error(f"Error maintaining history length: {str(e)}")
    
    def get_context_summary(self, session_id: str) -> str:
        """
        Get context summary for a session
        
        Args:
            session_id: Session ID
            
        Returns:
            Context summary string
        """
        session = self.get_session(session_id)
        if session:
            return session.context_summary
        return ""
    
    def update_context_summary(self, session_id: str, summary: str):
        """
        Update context summary for a session
        
        Args:
            session_id: Session ID
            summary: New context summary
        """
        session = self.get_session(session_id)
        if session:
            session.context_summary = summary
            self._store_session(session)
    
    def get_context_switches(self, session_id: str) -> List[ContextSwitchEvent]:
        """
        Get context switch events for a session
        
        Args:
            session_id: Session ID
            
        Returns:
            List of ContextSwitchEvent objects
        """
        try:
            events_key = f"context_switches:{session_id}"
            event_ids = self.redis_client.lrange(events_key, 0, -1)
            
            events = []
            for event_id in event_ids:
                event_key = f"context_switch:{session_id}:{event_id}"
                event_data = self.redis_client.get(event_key)
                if event_data:
                    event_dict = json.loads(event_data)
                    # Convert timestamp back to datetime
                    event_dict['timestamp'] = datetime.fromisoformat(event_dict['timestamp'])
                    events.append(ContextSwitchEvent(**event_dict))
            
            return events
            
        except Exception as e:
            logger.error(f"Error getting context switches for {session_id}: {str(e)}")
            return []
    
    def close_session(self, session_id: str):
        """
        Close a conversation session
        
        Args:
            session_id: Session ID
        """
        session = self.get_session(session_id)
        if session:
            session.active = False
            session.last_activity = datetime.utcnow()
            self._store_session(session)
            logger.info(f"Closed session {session_id}")
    
    def cleanup_expired_sessions(self):
        """Clean up expired sessions (run periodically)"""
        # Redis TTL will handle most cleanup, but we can add additional logic here
        logger.info("Cleaned up expired sessions")
    
    def get_session_statistics(self, session_id: str) -> Dict[str, Any]:
        """
        Get statistics for a session
        
        Args:
            session_id: Session ID
            
        Returns:
            Dictionary with session statistics
        """
        try:
            session = self.get_session(session_id)
            if not session:
                return {"error": "Session not found"}
            
            messages = self.get_conversation_history(session_id)
            context_switches = self.get_context_switches(session_id)
            
            # Calculate statistics
            user_messages = [msg for msg in messages if msg.message_type == MessageType.USER]
            assistant_messages = [msg for msg in messages if msg.message_type == MessageType.ASSISTANT]
            
            return {
                "session_id": session_id,
                "created_at": session.created_at.isoformat(),
                "last_activity": session.last_activity.isoformat(),
                "total_messages": len(messages),
                "user_messages": len(user_messages),
                "assistant_messages": len(assistant_messages),
                "context_switches": len(context_switches),
                "current_context": session.context_summary,
                "topic_keywords": session.topic_keywords,
                "session_duration": (session.last_activity - session.created_at).total_seconds(),
                "active": session.active
            }
            
        except Exception as e:
            logger.error(f"Error getting session statistics: {str(e)}")
            return {"error": str(e)}
    
    def search_conversations(self, query: str, user_id: Optional[str] = None, 
                           limit: int = 10) -> List[Dict[str, Any]]:
        """
        Search conversations by content
        
        Args:
            query: Search query
            user_id: Optional user ID filter
            limit: Maximum number of results
            
        Returns:
            List of search results
        """
        # This is a simplified search - in production, use more sophisticated search
        results = []
        
        try:
            # Get all session keys
            session_keys = self.redis_client.keys("session:*")
            
            for session_key in session_keys:
                session_data = self.redis_client.get(session_key)
                if session_data:
                    session_dict = json.loads(session_data)
                    
                    # Filter by user_id if provided
                    if user_id and session_dict.get('user_id') != user_id:
                        continue
                    
                    session_id = session_dict['session_id']
                    messages = self.get_conversation_history(session_id)
                    
                    # Search in messages
                    for message in messages:
                        if query.lower() in message.content.lower():
                            results.append({
                                "session_id": session_id,
                                "message_id": message.message_id,
                                "content": message.content,
                                "timestamp": message.timestamp.isoformat(),
                                "message_type": message.message_type.value
                            })
                            
                            if len(results) >= limit:
                                break
                    
                    if len(results) >= limit:
                        break
            
            return results
            
        except Exception as e:
            logger.error(f"Error searching conversations: {str(e)}")
            return []


# Example usage and testing
if __name__ == "__main__":
    # Initialize context manager
    context_manager = ConversationContextManager()
    
    # Create a new session
    session = context_manager.create_session(user_id="test_user")
    print(f"Created session: {session.session_id}")
    
    # Add some messages
    msg1 = context_manager.add_message(
        session.session_id, 
        MessageType.USER, 
        "Hello, I need help with Python programming"
    )
    print(f"Added message: {msg1.message_id}")
    
    msg2 = context_manager.add_message(
        session.session_id,
        MessageType.ASSISTANT,
        "I'd be happy to help you with Python programming. What specific topic would you like to learn about?"
    )
    
    msg3 = context_manager.add_message(
        session.session_id,
        MessageType.USER,
        "Let's talk about machine learning instead"
    )
    
    # Get conversation history
    history = context_manager.get_conversation_history(session.session_id)
    print(f"Conversation history: {len(history)} messages")
    
    # Get context switches
    switches = context_manager.get_context_switches(session.session_id)
    print(f"Context switches: {len(switches)}")
    
    # Get session statistics
    stats = context_manager.get_session_statistics(session.session_id)
    print(f"Session statistics: {stats}")
    
    # Close session
    context_manager.close_session(session.session_id) 