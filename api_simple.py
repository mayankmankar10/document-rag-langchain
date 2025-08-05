#!/usr/bin/env python3
"""
Simplified FastAPI Backend for Document RAG Query Interface

This module provides basic REST API endpoints for the web-based
query interface, integrating with your existing retrieval system.
"""

import asyncio
import logging
import os
import json
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from enum import Enum

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import your existing retrieval components
from qdrant_client import QdrantClient
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain.docstore.document import Document

# Simple enums for citation format
class CitationFormat(Enum):
    APA = "apa"
    MLA = "mla"
    CHICAGO = "chicago"

class MessageType(Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"

# Pydantic models for API requests/responses
class QueryRequest(BaseModel):
    query: str = Field(..., description="The user query")
    session_id: Optional[str] = Field(None, description="Session identifier")
    user_id: Optional[str] = Field(None, description="User identifier")
    citation_format: Optional[str] = Field("apa", description="Citation format")
    response_style: Optional[str] = Field("detailed", description="Response style")
    response_format: Optional[str] = Field("markdown", description="Response format")
    include_context: bool = Field(True, description="Whether to include conversation context")
    max_sources: Optional[int] = Field(5, description="Maximum number of sources")

class QueryResponse(BaseModel):
    """Response model for query processing"""
    query: str
    response: str
    sources: List[Dict[str, Any]]
    confidence: float
    query_type: str
    complexity: str
    processing_time: float
    context_used: bool
    citations: List[str]
    session_id: str
    word_count: int
    metadata: Dict[str, Any]
    timestamp: str

class SessionInfo(BaseModel):
    """Session information model"""
    session_id: str
    message_count: int
    current_topic: Optional[str]
    created_at: str
    last_activity: Optional[str]
    metadata: Dict[str, Any]

# FastAPI application
app = FastAPI(
    title="Document RAG Query Interface",
    description="Web-based interface for context-aware document retrieval and query processing",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
app.mount("/static", StaticFiles(directory="ui/static"), name="static")

# Global variables for the query engine components
qdrant_client = None
vector_store = None
embeddings = None

# Session storage (in production, use a proper database)
sessions: Dict[str, SessionInfo] = {}
conversation_history: Dict[str, List[Dict]] = {}

class SimpleQueryEngine:
    """Simplified query engine using your existing components"""
    
    def __init__(self):
        self.qdrant_host = os.getenv("QDRANT_HOST", "localhost")
        self.qdrant_port = int(os.getenv("QDRANT_PORT", "6333"))
        self.collection_name = os.getenv("COLLECTION_NAME", "documents")
        self.embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large")
        
        # Initialize components
        self._initialize_components()
    
    def _initialize_components(self):
        """Initialize Qdrant and embedding components"""
        try:
            # Initialize OpenAI embeddings
            self.embeddings = OpenAIEmbeddings(model=self.embedding_model)
            
            # Initialize Qdrant vector store
            self.vector_store = QdrantVectorStore.from_existing_collection(
                collection_name=self.collection_name,
                embedding=self.embeddings,
                url=f"http://{self.qdrant_host}:{self.qdrant_port}",
            )
            
            logger.info(f"✅ Successfully connected to Qdrant at {self.qdrant_host}:{self.qdrant_port}")
            
        except Exception as e:
            logger.error(f"❌ Error initializing query engine: {e}")
            self.vector_store = None
    
    async def process_query(self, request: QueryRequest) -> QueryResponse:
        """Process a query and return response"""
        start_time = datetime.now()
        
        try:
            if not self.vector_store:
                raise HTTPException(status_code=503, detail="Vector store not available")
            
            # Perform similarity search
            docs = self.vector_store.similarity_search(
                request.query, 
                k=request.max_sources or 5
            )
            
            # Create sources from documents
            sources = []
            for i, doc in enumerate(docs):
                source = {
                    "id": f"doc_{i}",
                    "title": doc.metadata.get("title", f"Document {i+1}"),
                    "content": doc.page_content[:500] + "..." if len(doc.page_content) > 500 else doc.page_content,
                    "confidence": 0.8,  # Placeholder confidence
                    "metadata": doc.metadata,
                    "page_number": doc.metadata.get("page", None),
                    "source_url": doc.metadata.get("source", None),
                    "google_drive_url": doc.metadata.get("google_drive_url", None)
                }
                sources.append(source)
            
            # Generate response using retrieved documents
            context = "\n\n".join([doc.page_content for doc in docs])
            response_text = await self._generate_response(request.query, context)
            
            # Calculate processing time
            processing_time = (datetime.now() - start_time).total_seconds()
            
            # Create citations
            citations = self._create_citations(docs, request.citation_format)
            
            return QueryResponse(
                query=request.query,
                response=response_text,
                sources=sources,
                confidence=0.8,  # Placeholder
                query_type="retrieval",
                complexity="medium",
                processing_time=processing_time,
                context_used=request.include_context,
                citations=citations,
                session_id=request.session_id or str(uuid.uuid4()),
                word_count=len(response_text.split()),
                metadata={"sources_count": len(sources)},
                timestamp=datetime.now(timezone.utc).isoformat()
            )
            
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            raise HTTPException(status_code=500, detail=f"Query processing failed: {str(e)}")
    
    async def _generate_response(self, query: str, context: str) -> str:
        """Generate response using OpenAI GPT"""
        try:
            import openai
            
            client = openai.OpenAI()
            
            prompt = f"""Based on the following context, please answer the user's question accurately and comprehensively.

Context:
{context}

Question: {query}

Please provide a detailed answer based on the context provided. If the context doesn't contain enough information to fully answer the question, please indicate what information is missing."""

            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that answers questions based on provided context."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=1000,
                temperature=0.1
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return f"Based on the retrieved documents, here's what I found relevant to your query: {context[:500]}..."
    
    def _create_citations(self, docs: List[Document], format_type: str) -> List[str]:
        """Create citations for the sources"""
        citations = []
        for i, doc in enumerate(docs):
            title = doc.metadata.get("title", f"Document {i+1}")
            source = doc.metadata.get("source", "Unknown source")
            citations.append(f"[{i+1}] {title} - {source}")
        return citations

# Initialize query engine
query_engine = None

@app.on_event("startup")
async def startup_event():
    """Initialize the query engine on startup"""
    global query_engine
    logger.info("🚀 Starting Document RAG API...")
    
    try:
        query_engine = SimpleQueryEngine()
        logger.info("✅ Query engine initialized successfully")
    except Exception as e:
        logger.error(f"❌ Failed to initialize query engine: {e}")
        query_engine = None

@app.get("/", response_class=HTMLResponse)
async def read_root():
    """Serve the main HTML page"""
    try:
        with open("ui/static/index.html", "r") as f:
            return HTMLResponse(content=f.read())
    except FileNotFoundError:
        return HTMLResponse(content="<h1>Document RAG API</h1><p>Static files not found. Please ensure ui/static/index.html exists.</p>")

@app.post("/api/query", response_model=QueryResponse)
async def process_query(request: QueryRequest):
    """Process a user query and return results"""
    if not query_engine:
        raise HTTPException(status_code=503, detail="Query engine not initialized")
    
    # Create session if not exists
    session_id = request.session_id or str(uuid.uuid4())
    if session_id not in sessions:
        sessions[session_id] = SessionInfo(
            session_id=session_id,
            message_count=0,
            current_topic=None,
            created_at=datetime.now(timezone.utc).isoformat(),
            last_activity=datetime.now(timezone.utc).isoformat(),
            metadata={}
        )
        conversation_history[session_id] = []
    
    # Update session
    sessions[session_id].message_count += 1
    sessions[session_id].last_activity = datetime.now(timezone.utc).isoformat()
    
    # Add user message to history
    conversation_history[session_id].append({
        "type": "user",
        "content": request.query,
        "timestamp": datetime.now(timezone.utc).isoformat()
    })
    
    # Process query
    response = await query_engine.process_query(request)
    
    # Add assistant response to history
    conversation_history[session_id].append({
        "type": "assistant",
        "content": response.response,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "sources": response.sources
    })
    
    return response

@app.get("/api/sessions/{session_id}")
async def get_session(session_id: str):
    """Get session information"""
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    
    return {
        "session": sessions[session_id],
        "conversation_history": conversation_history.get(session_id, [])
    }

@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    status = "healthy" if query_engine and query_engine.vector_store else "unhealthy"
    return {
        "status": status,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "version": "1.0.0"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)