"""
Source Attribution and Linking System

This module provides comprehensive source attribution and linking capabilities
for content chunks, including citation generation, source verification, and
linking back to original sources.
"""

import sys
import os
import re
import json
import uuid
from typing import Dict, List, Optional, Any, Tuple, Union
from dataclasses import dataclass, asdict
from datetime import datetime
from enum import Enum
from urllib.parse import urlparse, parse_qs
import hashlib

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from langchain_core.documents import Document
from pipeline.processing.enhanced_chunking import ChunkMetadata
from pipeline.state_management.fingerprint_db import FingerprintDatabase
from pipeline.state_management.file_fingerprinter import FileFingerprint


class CitationFormat(Enum):
    """Supported citation formats"""
    APA = "apa"
    MLA = "mla"
    CHICAGO = "chicago"
    HARVARD = "harvard"
    IEEE = "ieee"
    PLAIN = "plain"
    MARKDOWN = "markdown"
    HTML = "html"


class SourceType(Enum):
    """Types of source materials"""
    DOCUMENT = "document"
    SPREADSHEET = "spreadsheet"
    PRESENTATION = "presentation"
    IMAGE = "image"
    VIDEO = "video"
    AUDIO = "audio"
    WEB_PAGE = "web_page"
    DATABASE = "database"
    API = "api"
    OTHER = "other"


@dataclass
class SourceAttribution:
    """Comprehensive source attribution for a content chunk"""
    attribution_id: str
    chunk_id: str
    source_file_id: str
    source_file_name: str
    source_file_type: str
    source_url: str
    google_drive_url: Optional[str] = None
    
    # Location information
    page_number: Optional[int] = None
    slide_number: Optional[int] = None
    sheet_name: Optional[str] = None
    row_number: Optional[int] = None
    column_headers: Optional[List[str]] = None
    section_title: Optional[str] = None
    heading: Optional[str] = None
    paragraph_index: Optional[int] = None
    
    # Content metadata
    content_type: Optional[str] = None
    content_length: Optional[int] = None
    content_hash: Optional[str] = None
    
    # Citation information
    author: Optional[str] = None
    title: Optional[str] = None
    publication_date: Optional[str] = None
    access_date: Optional[str] = None
    version: Optional[str] = None
    
    # Quality and confidence metrics
    extraction_confidence: Optional[float] = None
    quality_score: Optional[float] = None
    
    # Timestamps
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    
    # Additional metadata
    metadata: Optional[Dict[str, Any]] = None
    
    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.utcnow().isoformat()
        if self.updated_at is None:
            self.updated_at = self.created_at
        if self.access_date is None:
            self.access_date = datetime.utcnow().strftime("%Y-%m-%d")
        if self.metadata is None:
            self.metadata = {}


@dataclass
class CitationResult:
    """Result of citation generation"""
    citation: str
    format: CitationFormat
    source_attribution: SourceAttribution
    confidence: float
    warnings: List[str]
    
    def __post_init__(self):
        if self.warnings is None:
            self.warnings = []


class SourceAttributionManager:
    """
    Manages source attribution and citation generation for content chunks
    """
    
    def __init__(self, fingerprint_db: FingerprintDatabase):
        """
        Initialize the source attribution manager
        
        Args:
            fingerprint_db: Database for storing fingerprints and metadata
        """
        self.fingerprint_db = fingerprint_db
        self._init_attribution_storage()
    
    def _init_attribution_storage(self):
        """Initialize source attribution storage table"""
        with self.fingerprint_db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS source_attributions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    attribution_id TEXT UNIQUE NOT NULL,
                    chunk_id TEXT NOT NULL,
                    source_file_id TEXT NOT NULL,
                    source_file_name TEXT NOT NULL,
                    source_file_type TEXT NOT NULL,
                    source_url TEXT,
                    google_drive_url TEXT,
                    page_number INTEGER,
                    slide_number INTEGER,
                    sheet_name TEXT,
                    row_number INTEGER,
                    column_headers TEXT,
                    section_title TEXT,
                    heading TEXT,
                    paragraph_index INTEGER,
                    content_type TEXT,
                    content_length INTEGER,
                    content_hash TEXT,
                    author TEXT,
                    title TEXT,
                    publication_date TEXT,
                    access_date TEXT,
                    version TEXT,
                    extraction_confidence REAL,
                    quality_score REAL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    metadata TEXT,
                    FOREIGN KEY (chunk_id) REFERENCES chunks (chunk_id),
                    FOREIGN KEY (source_file_id) REFERENCES files (file_id)
                )
            """)
            
            # Create indexes for performance
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_attribution_chunk_id ON source_attributions(chunk_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_attribution_source_file_id ON source_attributions(source_file_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_attribution_created_at ON source_attributions(created_at)")
    
    def create_attribution_from_chunk(self, chunk_metadata: ChunkMetadata, 
                                    content: str = None,
                                    additional_metadata: Dict[str, Any] = None) -> SourceAttribution:
        """
        Create source attribution from chunk metadata
        
        Args:
            chunk_metadata: Metadata from enhanced chunking system
            content: Optional content for hashing
            additional_metadata: Additional metadata to include
            
        Returns:
            SourceAttribution object
        """
        attribution_id = str(uuid.uuid4())
        
        # Calculate content hash if content provided
        content_hash = None
        content_length = None
        if content:
            content_hash = hashlib.sha256(content.encode('utf-8')).hexdigest()
            content_length = len(content)
        
        # Merge additional metadata
        metadata = chunk_metadata.metadata.copy() if hasattr(chunk_metadata, 'metadata') else {}
        if additional_metadata:
            metadata.update(additional_metadata)
        
        # Extract author and title from metadata or file info
        author = self._extract_author_from_metadata(metadata, chunk_metadata)
        title = self._extract_title_from_metadata(metadata, chunk_metadata)
        
        attribution = SourceAttribution(
            attribution_id=attribution_id,
            chunk_id=chunk_metadata.chunk_id,
            source_file_id=chunk_metadata.source_file_id,
            source_file_name=chunk_metadata.source_file_name,
            source_file_type=chunk_metadata.source_file_type,
            source_url=chunk_metadata.google_drive_url,
            google_drive_url=chunk_metadata.google_drive_url,
            page_number=chunk_metadata.page_number,
            slide_number=chunk_metadata.slide_number,
            sheet_name=chunk_metadata.sheet_name,
            row_number=chunk_metadata.row_number,
            column_headers=chunk_metadata.column_headers,
            section_title=chunk_metadata.section_title,
            heading=chunk_metadata.heading,
            content_type=chunk_metadata.content_type,
            content_length=content_length,
            content_hash=content_hash,
            author=author,
            title=title,
            extraction_confidence=chunk_metadata.extraction_confidence,
            quality_score=chunk_metadata.quality_score,
            metadata=metadata
        )
        
        return attribution
    
    def store_attribution(self, attribution: SourceAttribution) -> bool:
        """
        Store source attribution in database
        
        Args:
            attribution: SourceAttribution to store
            
        Returns:
            True if successful, False otherwise
        """
        try:
            with self.fingerprint_db.get_connection() as conn:
                cursor = conn.cursor()
                
                # Convert column_headers to JSON string if it's a list
                column_headers_json = None
                if attribution.column_headers:
                    column_headers_json = json.dumps(attribution.column_headers)
                
                # Convert metadata to JSON string
                metadata_json = None
                if attribution.metadata:
                    metadata_json = json.dumps(attribution.metadata)
                
                cursor.execute("""
                    INSERT OR REPLACE INTO source_attributions (
                        attribution_id, chunk_id, source_file_id, source_file_name,
                        source_file_type, source_url, google_drive_url, page_number,
                        slide_number, sheet_name, row_number, column_headers,
                        section_title, heading, paragraph_index, content_type,
                        content_length, content_hash, author, title, publication_date,
                        access_date, version, extraction_confidence, quality_score,
                        created_at, updated_at, metadata
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    attribution.attribution_id,
                    attribution.chunk_id,
                    attribution.source_file_id,
                    attribution.source_file_name,
                    attribution.source_file_type,
                    attribution.source_url,
                    attribution.google_drive_url,
                    attribution.page_number,
                    attribution.slide_number,
                    attribution.sheet_name,
                    attribution.row_number,
                    column_headers_json,
                    attribution.section_title,
                    attribution.heading,
                    attribution.paragraph_index,
                    attribution.content_type,
                    attribution.content_length,
                    attribution.content_hash,
                    attribution.author,
                    attribution.title,
                    attribution.publication_date,
                    attribution.access_date,
                    attribution.version,
                    attribution.extraction_confidence,
                    attribution.quality_score,
                    attribution.created_at,
                    attribution.updated_at,
                    metadata_json
                ))
                
                conn.commit()
                return True
                
        except Exception as e:
            print(f"Error storing source attribution: {e}")
            return False
    
    def get_attribution(self, attribution_id: str) -> Optional[SourceAttribution]:
        """
        Retrieve source attribution by ID
        
        Args:
            attribution_id: ID of the attribution to retrieve
            
        Returns:
            SourceAttribution object or None if not found
        """
        try:
            with self.fingerprint_db.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT attribution_id, chunk_id, source_file_id, source_file_name,
                           source_file_type, source_url, google_drive_url, page_number,
                           slide_number, sheet_name, row_number, column_headers,
                           section_title, heading, paragraph_index, content_type,
                           content_length, content_hash, author, title, publication_date,
                           access_date, version, extraction_confidence, quality_score,
                           created_at, updated_at, metadata
                    FROM source_attributions WHERE attribution_id = ?
                """, (attribution_id,))
                
                row = cursor.fetchone()
                if not row:
                    return None
                
                # Parse JSON fields
                column_headers = None
                if row[11]:  # column_headers
                    try:
                        column_headers = json.loads(row[11])
                    except:
                        column_headers = None
                
                metadata = None
                if row[27]:  # metadata
                    try:
                        metadata = json.loads(row[27])
                    except:
                        metadata = {}
                
                return SourceAttribution(
                    attribution_id=row[0],
                    chunk_id=row[1],
                    source_file_id=row[2],
                    source_file_name=row[3],
                    source_file_type=row[4],
                    source_url=row[5],
                    google_drive_url=row[6],
                    page_number=row[7],
                    slide_number=row[8],
                    sheet_name=row[9],
                    row_number=row[10],
                    column_headers=column_headers,
                    section_title=row[12],
                    heading=row[13],
                    paragraph_index=row[14],
                    content_type=row[15],
                    content_length=row[16],
                    content_hash=row[17],
                    author=row[18],
                    title=row[19],
                    publication_date=row[20],
                    access_date=row[21],
                    version=row[22],
                    extraction_confidence=row[23],
                    quality_score=row[24],
                    created_at=row[25],
                    updated_at=row[26],
                    metadata=metadata
                )
                
        except Exception as e:
            print(f"Error retrieving source attribution: {e}")
            return None
    
    def get_attribution_by_chunk(self, chunk_id: str) -> Optional[SourceAttribution]:
        """
        Retrieve source attribution by chunk ID
        
        Args:
            chunk_id: ID of the chunk
            
        Returns:
            SourceAttribution object or None if not found
        """
        try:
            with self.fingerprint_db.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT attribution_id FROM source_attributions 
                    WHERE chunk_id = ? 
                    ORDER BY created_at DESC 
                    LIMIT 1
                """, (chunk_id,))
                
                row = cursor.fetchone()
                if row:
                    return self.get_attribution(row[0])
                
                return None
                
        except Exception as e:
            print(f"Error retrieving attribution by chunk: {e}")
            return None
    
    def generate_citation(self, attribution: SourceAttribution, 
                         format: CitationFormat = CitationFormat.APA) -> CitationResult:
        """
        Generate citation from source attribution
        
        Args:
            attribution: SourceAttribution to generate citation from
            format: Citation format to use
            
        Returns:
            CitationResult with generated citation
        """
        warnings = []
        confidence = 1.0
        
        try:
            if format == CitationFormat.APA:
                citation = self._generate_apa_citation(attribution, warnings)
            elif format == CitationFormat.MLA:
                citation = self._generate_mla_citation(attribution, warnings)
            elif format == CitationFormat.CHICAGO:
                citation = self._generate_chicago_citation(attribution, warnings)
            elif format == CitationFormat.HARVARD:
                citation = self._generate_harvard_citation(attribution, warnings)
            elif format == CitationFormat.IEEE:
                citation = self._generate_ieee_citation(attribution, warnings)
            elif format == CitationFormat.PLAIN:
                citation = self._generate_plain_citation(attribution, warnings)
            elif format == CitationFormat.MARKDOWN:
                citation = self._generate_markdown_citation(attribution, warnings)
            elif format == CitationFormat.HTML:
                citation = self._generate_html_citation(attribution, warnings)
            else:
                citation = self._generate_plain_citation(attribution, warnings)
                warnings.append(f"Unsupported citation format: {format.value}")
            
            # Adjust confidence based on available information
            if not attribution.author:
                confidence -= 0.2
                warnings.append("Author information not available")
            if not attribution.title:
                confidence -= 0.1
                warnings.append("Title information not available")
            if not attribution.publication_date:
                confidence -= 0.1
                warnings.append("Publication date not available")
            
            confidence = max(0.0, confidence)
            
            return CitationResult(
                citation=citation,
                format=format,
                source_attribution=attribution,
                confidence=confidence,
                warnings=warnings
            )
            
        except Exception as e:
            return CitationResult(
                citation=f"Error generating citation: {str(e)}",
                format=format,
                source_attribution=attribution,
                confidence=0.0,
                warnings=[f"Citation generation error: {str(e)}"]
            )
    
    def _generate_apa_citation(self, attribution: SourceAttribution, warnings: List[str]) -> str:
        """Generate APA format citation"""
        parts = []
        
        # Author
        if attribution.author:
            parts.append(f"{attribution.author}.")
        else:
            parts.append("[Author Unknown].")
        
        # Publication date
        if attribution.publication_date:
            parts.append(f"({attribution.publication_date}).")
        else:
            parts.append(f"({datetime.now().year}).")
        
        # Title
        if attribution.title:
            parts.append(f"{attribution.title}.")
        else:
            parts.append(f"{attribution.source_file_name}.")
        
        # Location information
        location_parts = []
        if attribution.page_number:
            location_parts.append(f"p. {attribution.page_number}")
        if attribution.slide_number:
            location_parts.append(f"slide {attribution.slide_number}")
        if attribution.sheet_name:
            location_parts.append(f"sheet '{attribution.sheet_name}'")
        if attribution.section_title:
            location_parts.append(f"section '{attribution.section_title}'")
        
        if location_parts:
            parts.append(f"({', '.join(location_parts)}).")
        
        # URL
        if attribution.google_drive_url:
            parts.append(f"Retrieved from {attribution.google_drive_url}")
        
        return " ".join(parts)
    
    def _generate_mla_citation(self, attribution: SourceAttribution, warnings: List[str]) -> str:
        """Generate MLA format citation"""
        parts = []
        
        # Author
        if attribution.author:
            parts.append(f"{attribution.author}.")
        
        # Title
        if attribution.title:
            parts.append(f'"{attribution.title}."')
        else:
            parts.append(f'"{attribution.source_file_name}."')
        
        # Publication info
        if attribution.publication_date:
            parts.append(f"{attribution.publication_date}.")
        
        # Location information
        location_parts = []
        if attribution.page_number:
            location_parts.append(f"p. {attribution.page_number}")
        if attribution.slide_number:
            location_parts.append(f"slide {attribution.slide_number}")
        
        if location_parts:
            parts.append(f"{', '.join(location_parts)}.")
        
        # Web source
        if attribution.google_drive_url:
            parts.append(f"Web. {attribution.access_date}.")
        
        return " ".join(parts)
    
    def _generate_chicago_citation(self, attribution: SourceAttribution, warnings: List[str]) -> str:
        """Generate Chicago format citation"""
        parts = []
        
        # Author
        if attribution.author:
            parts.append(f"{attribution.author}.")
        
        # Title
        if attribution.title:
            parts.append(f'"{attribution.title}."')
        else:
            parts.append(f'"{attribution.source_file_name}."')
        
        # Location information
        location_parts = []
        if attribution.page_number:
            location_parts.append(f"p. {attribution.page_number}")
        if attribution.slide_number:
            location_parts.append(f"slide {attribution.slide_number}")
        
        if location_parts:
            parts.append(f"({', '.join(location_parts)}).")
        
        # Access information
        if attribution.google_drive_url:
            parts.append(f"Accessed {attribution.access_date}. {attribution.google_drive_url}.")
        
        return " ".join(parts)
    
    def _generate_harvard_citation(self, attribution: SourceAttribution, warnings: List[str]) -> str:
        """Generate Harvard format citation"""
        parts = []
        
        # Author and year
        if attribution.author and attribution.publication_date:
            parts.append(f"{attribution.author} ({attribution.publication_date})")
        elif attribution.author:
            parts.append(f"{attribution.author} ({datetime.now().year})")
        else:
            parts.append(f"[Author Unknown] ({datetime.now().year})")
        
        # Title
        if attribution.title:
            parts.append(f'"{attribution.title}",')
        else:
            parts.append(f'"{attribution.source_file_name}",')
        
        # Location information
        location_parts = []
        if attribution.page_number:
            location_parts.append(f"p. {attribution.page_number}")
        if attribution.slide_number:
            location_parts.append(f"slide {attribution.slide_number}")
        
        if location_parts:
            parts.append(f"({', '.join(location_parts)}),")
        
        # URL
        if attribution.google_drive_url:
            parts.append(f"available at: {attribution.google_drive_url}")
        
        return " ".join(parts)
    
    def _generate_ieee_citation(self, attribution: SourceAttribution, warnings: List[str]) -> str:
        """Generate IEEE format citation"""
        parts = []
        
        # Author
        if attribution.author:
            parts.append(f"{attribution.author},")
        
        # Title
        if attribution.title:
            parts.append(f'"{attribution.title},"')
        else:
            parts.append(f'"{attribution.source_file_name},"')
        
        # Publication date
        if attribution.publication_date:
            parts.append(f"{attribution.publication_date}.")
        
        # Location information
        location_parts = []
        if attribution.page_number:
            location_parts.append(f"p. {attribution.page_number}")
        if attribution.slide_number:
            location_parts.append(f"slide {attribution.slide_number}")
        
        if location_parts:
            parts.append(f"({', '.join(location_parts)})")
        
        # URL
        if attribution.google_drive_url:
            parts.append(f"[Online]. Available: {attribution.google_drive_url}")
        
        return " ".join(parts)
    
    def _generate_plain_citation(self, attribution: SourceAttribution, warnings: List[str]) -> str:
        """Generate plain text citation"""
        parts = []
        
        # File name
        parts.append(attribution.source_file_name)
        
        # Location information
        location_parts = []
        if attribution.page_number:
            location_parts.append(f"Page {attribution.page_number}")
        if attribution.slide_number:
            location_parts.append(f"Slide {attribution.slide_number}")
        if attribution.sheet_name:
            location_parts.append(f"Sheet '{attribution.sheet_name}'")
        if attribution.section_title:
            location_parts.append(f"Section '{attribution.section_title}'")
        
        if location_parts:
            parts.append(f"({', '.join(location_parts)})")
        
        return " ".join(parts)
    
    def _generate_markdown_citation(self, attribution: SourceAttribution, warnings: List[str]) -> str:
        """Generate Markdown format citation"""
        # File name as link if URL available
        if attribution.google_drive_url:
            citation = f"[{attribution.source_file_name}]({attribution.google_drive_url})"
        else:
            citation = f"**{attribution.source_file_name}**"
        
        # Location information
        location_parts = []
        if attribution.page_number:
            location_parts.append(f"Page {attribution.page_number}")
        if attribution.slide_number:
            location_parts.append(f"Slide {attribution.slide_number}")
        if attribution.sheet_name:
            location_parts.append(f"Sheet '{attribution.sheet_name}'")
        if attribution.section_title:
            location_parts.append(f"Section '{attribution.section_title}'")
        
        if location_parts:
            citation += f" ({', '.join(location_parts)})"
        
        return citation
    
    def _generate_html_citation(self, attribution: SourceAttribution, warnings: List[str]) -> str:
        """Generate HTML format citation"""
        # File name as link if URL available
        if attribution.google_drive_url:
            citation = f'<a href="{attribution.google_drive_url}" target="_blank">{attribution.source_file_name}</a>'
        else:
            citation = f"<strong>{attribution.source_file_name}</strong>"
        
        # Location information
        location_parts = []
        if attribution.page_number:
            location_parts.append(f"Page {attribution.page_number}")
        if attribution.slide_number:
            location_parts.append(f"Slide {attribution.slide_number}")
        if attribution.sheet_name:
            location_parts.append(f"Sheet '{attribution.sheet_name}'")
        if attribution.section_title:
            location_parts.append(f"Section '{attribution.section_title}'")
        
        if location_parts:
            citation += f" <em>({', '.join(location_parts)})</em>"
        
        return citation
    
    def _extract_author_from_metadata(self, metadata: Dict[str, Any], 
                                    chunk_metadata: ChunkMetadata) -> Optional[str]:
        """Extract author information from metadata"""
        # Check various metadata fields for author information
        author_fields = ['author', 'creator', 'Author', 'Creator', 'dc:creator']
        
        for field in author_fields:
            if field in metadata and metadata[field]:
                return str(metadata[field])
        
        # Check if we can extract from Google Drive metadata
        if hasattr(chunk_metadata, 'google_drive_url') and chunk_metadata.google_drive_url:
            # Could potentially extract owner information from Google Drive API
            # For now, return None - this could be enhanced with Drive API integration
            pass
        
        return None
    
    def _extract_title_from_metadata(self, metadata: Dict[str, Any], 
                                   chunk_metadata: ChunkMetadata) -> Optional[str]:
        """Extract title information from metadata"""
        # Check various metadata fields for title information
        title_fields = ['title', 'Title', 'dc:title', 'subject', 'Subject']
        
        for field in title_fields:
            if field in metadata and metadata[field]:
                return str(metadata[field])
        
        # Use section title or heading if available
        if chunk_metadata.section_title:
            return chunk_metadata.section_title
        if chunk_metadata.heading:
            return chunk_metadata.heading
        
        # Fall back to file name without extension
        if chunk_metadata.source_file_name:
            name_parts = chunk_metadata.source_file_name.rsplit('.', 1)
            return name_parts[0]
        
        return None
    
    def get_source_verification(self, attribution: SourceAttribution) -> Dict[str, Any]:
        """
        Verify source attribution information
        
        Args:
            attribution: SourceAttribution to verify
            
        Returns:
            Dictionary with verification results
        """
        verification = {
            'attribution_id': attribution.attribution_id,
            'verified': True,
            'issues': [],
            'recommendations': [],
            'confidence': 1.0
        }
        
        # Check for missing essential information
        if not attribution.source_file_name:
            verification['issues'].append("Missing source file name")
            verification['confidence'] -= 0.3
        
        if not attribution.source_url and not attribution.google_drive_url:
            verification['issues'].append("Missing source URL")
            verification['confidence'] -= 0.2
        
        if not attribution.content_type:
            verification['issues'].append("Missing content type")
            verification['confidence'] -= 0.1
        
        # Check for potential data quality issues
        if attribution.quality_score and attribution.quality_score < 0.5:
            verification['issues'].append("Low quality score")
            verification['confidence'] -= 0.2
        
        if attribution.extraction_confidence and attribution.extraction_confidence < 0.7:
            verification['issues'].append("Low extraction confidence")
            verification['confidence'] -= 0.1
        
        # Generate recommendations
        if not attribution.author:
            verification['recommendations'].append("Consider adding author information")
        
        if not attribution.title:
            verification['recommendations'].append("Consider adding title information")
        
        if not attribution.publication_date:
            verification['recommendations'].append("Consider adding publication date")
        
        # Overall verification
        verification['confidence'] = max(0.0, verification['confidence'])
        verification['verified'] = verification['confidence'] > 0.5
        
        return verification
    
    def get_attribution_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about source attributions
        
        Returns:
            Dictionary with attribution statistics
        """
        try:
            with self.fingerprint_db.get_connection() as conn:
                cursor = conn.cursor()
                
                # Total attributions
                cursor.execute("SELECT COUNT(*) FROM source_attributions")
                total_attributions = cursor.fetchone()[0]
                
                # By file type
                cursor.execute("""
                    SELECT source_file_type, COUNT(*) 
                    FROM source_attributions 
                    GROUP BY source_file_type
                """)
                by_file_type = dict(cursor.fetchall())
                
                # By content type
                cursor.execute("""
                    SELECT content_type, COUNT(*) 
                    FROM source_attributions 
                    WHERE content_type IS NOT NULL
                    GROUP BY content_type
                """)
                by_content_type = dict(cursor.fetchall())
                
                # Average quality scores
                cursor.execute("""
                    SELECT AVG(quality_score), AVG(extraction_confidence)
                    FROM source_attributions 
                    WHERE quality_score IS NOT NULL AND extraction_confidence IS NOT NULL
                """)
                avg_scores = cursor.fetchone()
                
                # Recent activity
                cursor.execute("""
                    SELECT COUNT(*) FROM source_attributions 
                    WHERE created_at > datetime('now', '-24 hours')
                """)
                recent_activity = cursor.fetchone()[0]
                
                return {
                    'total_attributions': total_attributions,
                    'by_file_type': by_file_type,
                    'by_content_type': by_content_type,
                    'average_quality_score': avg_scores[0] if avg_scores[0] else 0.0,
                    'average_extraction_confidence': avg_scores[1] if avg_scores[1] else 0.0,
                    'recent_activity_24h': recent_activity,
                    'timestamp': datetime.utcnow().isoformat()
                }
                
        except Exception as e:
            print(f"Error getting attribution statistics: {e}")
            return {
                'error': str(e),
                'timestamp': datetime.utcnow().isoformat()
            }


class SourceLinkingService:
    """
    Service for managing source links and navigation
    """
    
    def __init__(self, attribution_manager: SourceAttributionManager):
        """
        Initialize the source linking service
        
        Args:
            attribution_manager: SourceAttributionManager instance
        """
        self.attribution_manager = attribution_manager
    
    def create_source_link(self, chunk_id: str, format: str = "url") -> Optional[str]:
        """
        Create a link to the source of a chunk
        
        Args:
            chunk_id: ID of the chunk
            format: Format of the link (url, citation, reference)
            
        Returns:
            Source link or None if not found
        """
        attribution = self.attribution_manager.get_attribution_by_chunk(chunk_id)
        if not attribution:
            return None
        
        if format == "url":
            return attribution.google_drive_url or attribution.source_url
        elif format == "citation":
            result = self.attribution_manager.generate_citation(attribution, CitationFormat.PLAIN)
            return result.citation
        elif format == "reference":
            return self._create_reference_link(attribution)
        else:
            return attribution.google_drive_url or attribution.source_url
    
    def _create_reference_link(self, attribution: SourceAttribution) -> str:
        """Create a formatted reference link"""
        parts = [attribution.source_file_name]
        
        if attribution.page_number:
            parts.append(f"Page {attribution.page_number}")
        if attribution.slide_number:
            parts.append(f"Slide {attribution.slide_number}")
        if attribution.sheet_name:
            parts.append(f"Sheet '{attribution.sheet_name}'")
        if attribution.section_title:
            parts.append(f"Section '{attribution.section_title}'")
        
        return " - ".join(parts)
    
    def get_source_context(self, chunk_id: str) -> Optional[Dict[str, Any]]:
        """
        Get contextual information about a chunk's source
        
        Args:
            chunk_id: ID of the chunk
            
        Returns:
            Dictionary with source context information
        """
        attribution = self.attribution_manager.get_attribution_by_chunk(chunk_id)
        if not attribution:
            return None
        
        context = {
            'source_file': attribution.source_file_name,
            'source_type': attribution.source_file_type,
            'source_url': attribution.google_drive_url or attribution.source_url,
            'location': self._get_location_description(attribution),
            'content_type': attribution.content_type,
            'quality_score': attribution.quality_score,
            'extraction_confidence': attribution.extraction_confidence,
            'created_at': attribution.created_at
        }
        
        return context
    
    def _get_location_description(self, attribution: SourceAttribution) -> str:
        """Get human-readable location description"""
        location_parts = []
        
        if attribution.page_number:
            location_parts.append(f"Page {attribution.page_number}")
        if attribution.slide_number:
            location_parts.append(f"Slide {attribution.slide_number}")
        if attribution.sheet_name:
            location_parts.append(f"Sheet '{attribution.sheet_name}'")
        if attribution.row_number:
            location_parts.append(f"Row {attribution.row_number}")
        if attribution.section_title:
            location_parts.append(f"Section '{attribution.section_title}'")
        if attribution.heading:
            location_parts.append(f"Heading '{attribution.heading}'")
        
        return ", ".join(location_parts) if location_parts else "Unknown location"


# Example usage and testing
if __name__ == "__main__":
    from pipeline.state_management.fingerprint_db import FingerprintDatabase
    from pipeline.processing.enhanced_chunking import ChunkMetadata, MetadataType
    
    # Initialize components
    fingerprint_db = FingerprintDatabase()
    attribution_manager = SourceAttributionManager(fingerprint_db)
    linking_service = SourceLinkingService(attribution_manager)
    
    # Create test chunk metadata
    chunk_metadata = ChunkMetadata(
        chunk_id="test_chunk_1",
        chunk_hash="abc123",
        source_file_id="file_1",
        source_file_name="Test Document.pdf",
        source_file_type="pdf",
        google_drive_url="https://drive.google.com/file/d/test123",
        chunk_index=0,
        chunk_size=500,
        chunk_overlap=50,
        content_type="text",
        page_number=1,
        section_title="Introduction",
        quality_score=0.8,
        extraction_confidence=0.9
    )
    
    # Create attribution
    attribution = attribution_manager.create_attribution_from_chunk(
        chunk_metadata,
        content="This is test content for attribution",
        additional_metadata={"author": "John Doe", "title": "Test Document"}
    )
    
    # Store attribution
    success = attribution_manager.store_attribution(attribution)
    print(f"Attribution stored: {success}")
    
    # Generate citations
    for format in CitationFormat:
        citation_result = attribution_manager.generate_citation(attribution, format)
        print(f"{format.value.upper()}: {citation_result.citation}")
    
    # Test source linking
    source_link = linking_service.create_source_link("test_chunk_1")
    print(f"Source link: {source_link}")
    
    # Get source context
    context = linking_service.get_source_context("test_chunk_1")
    print(f"Source context: {context}")
    
    # Get statistics
    stats = attribution_manager.get_attribution_statistics()
    print(f"Attribution statistics: {stats}") 