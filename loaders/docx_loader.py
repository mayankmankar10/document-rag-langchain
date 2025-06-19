import os
from typing import List, Dict, Any
from langchain_core.documents import Document
from docx import Document as DocxDocument
import mammoth
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from loaders.image_extractor import extract_images_from_docx
from tools.vision_tool import analyze_images_with_vision_model, VISION_PROMPT

load_dotenv()

DOCX_IMAGE_DIR = "docx_images"
os.makedirs(DOCX_IMAGE_DIR, exist_ok=True)

def extract_tables(doc: DocxDocument) -> List[Dict[str, Any]]:
    """Extract tables from the document with their structure preserved."""
    tables = []
    for table in doc.tables:
        # Get header row
        header = []
        for cell in table.rows[0].cells:
            header.append(cell.text.strip())
        
        # Get data rows
        data = []
        for row in table.rows[1:]:
            row_data = {}
            for i, cell in enumerate(row.cells):
                if i < len(header):  # Ensure we have a header for this column
                    row_data[header[i]] = cell.text.strip()
            data.append(row_data)
        
        tables.append({
            "header": header,
            "data": data
        })
    return tables

def extract_structured_content(doc: DocxDocument) -> List[Dict[str, Any]]:
    """Extract content with structure (paragraphs, headings, lists) preserved."""
    content = []
    
    for paragraph in doc.paragraphs:
        # Skip empty paragraphs
        if not paragraph.text.strip():
            continue
        
        # Determine content type based on style
        style = paragraph.style.name.lower()
        content_type = "paragraph"
        if "heading" in style:
            content_type = f"heading{style[-1]}" if style[-1].isdigit() else "heading"
        elif "list" in style:
            content_type = "list_item"
            
        content.append({
            "type": content_type,
            "text": paragraph.text.strip(),
            "style": style
        })
    
    return content

def extract_semantic_html(file_path: str) -> str:
    """Convert DOCX to semantic HTML using Mammoth."""
    with open(file_path, "rb") as docx_file:
        result = mammoth.convert_to_html(docx_file)
        return result.value

def parse_html_content(html: str) -> List[Dict[str, Any]]:
    """Parse HTML content into structured blocks."""
    soup = BeautifulSoup(html, 'html.parser')
    content = []
    
    for element in soup.find_all(['p', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'ul', 'ol', 'li', 'table']):
        if element.name.startswith('h'):
            content.append({
                "type": f"heading{element.name[1]}",
                "text": element.get_text().strip()
            })
        elif element.name == 'p':
            content.append({
                "type": "paragraph",
                "text": element.get_text().strip()
            })
        elif element.name in ['ul', 'ol']:
            list_type = "unordered" if element.name == 'ul' else "ordered"
            items = [item.get_text().strip() for item in element.find_all('li')]
            content.append({
                "type": "list",
                "list_type": list_type,
                "items": items
            })
        elif element.name == 'table':
            rows = []
            for row in element.find_all('tr'):
                cells = [cell.get_text().strip() for cell in row.find_all(['td', 'th'])]
                rows.append(cells)
            content.append({
                "type": "table",
                "rows": rows
            })
    
    return content

def load_docx_as_langchain_docs(file_path: str) -> List[Document]:
    """
    Load a DOCX file and return a list of LangChain Document objects with preserved structure.
    Uses both python-docx for direct structure access and Mammoth for semantic HTML conversion.
    
    Args:
        file_path (str): Path to the DOCX file to process.
        
    Returns:
        List[Document]: List of LangChain Document objects containing structured content and image analysis.
    """
    docs = []
    
    # 1. Extract structured content using python-docx
    doc = DocxDocument(file_path)
    structured_content = extract_structured_content(doc)
    tables = extract_tables(doc)
    
    # 2. Extract semantic HTML using Mammoth
    html_content = extract_semantic_html(file_path)
    semantic_content = parse_html_content(html_content)
    
    # 3. Create documents from structured content
    for content in structured_content:
        docs.append(Document(
            page_content=content["text"],
            metadata={
                "source": file_path,
                "file_type": "docx",
                "content_type": content["type"],
                "style": content.get("style", "default")
            }
        ))
    
    # 4. Create documents from tables
    for table in tables:
        # Convert table to string representation
        table_str = "\n".join([
            "\t".join(table["header"]),  # Header row
            *["\t".join(str(val) for val in row.values()) for row in table["data"]]  # Data rows
        ])
        docs.append(Document(
            page_content=table_str,
            metadata={
                "source": file_path,
                "file_type": "docx",
                "content_type": "table",
                "columns": table["header"]
            }
        ))
    
    # 5. Extract and analyze images
    images = extract_images_from_docx(file_path, DOCX_IMAGE_DIR)
    image_docs = analyze_images_with_vision_model(images, prompt=VISION_PROMPT)
    docs.extend(image_docs)
    
    return docs

if __name__ == "__main__":
    # Example usage
    import sys
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
        docs = load_docx_as_langchain_docs(file_path)
        print(f"\nProcessed {len(docs)} documents from {file_path}")
        print(docs)
        
        # Group documents by type for better overview
        content_types = {}
        for doc in docs:
            content_type = doc.metadata.get("content_type", "unknown")
            if content_type not in content_types:
                content_types[content_type] = 0
            content_types[content_type] += 1
        
        print("\nContent breakdown:")
        for content_type, count in content_types.items():
            print(f"- {content_type}: {count} items")
        
        print("\nFirst few documents preview:")
        for i, doc in enumerate(docs[:3], 1):
            print(f"\nDocument {i}:")
            print(f"Type: {doc.metadata.get('content_type', 'unknown')}")
            print(f"Content preview: {doc.page_content[:200]}...") 
    