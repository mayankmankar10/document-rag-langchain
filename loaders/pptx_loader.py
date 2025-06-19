import os
from typing import List, Dict, Any
from langchain_core.documents import Document
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from dotenv import load_dotenv
from tools.vision_tool import analyze_images_with_vision_model, VISION_PROMPT

load_dotenv()

PPTX_IMAGE_DIR = "pptx_images"
os.makedirs(PPTX_IMAGE_DIR, exist_ok=True)

# Minimum dimensions for meaningful images (in EMUs - English Metric Units)
MIN_IMAGE_WIDTH = 500000  # ~50px
MIN_IMAGE_HEIGHT = 500000  # ~50px

# Maximum coverage of slide (as a ratio)
MAX_SLIDE_COVERAGE = 0.9

def is_meaningful_image(shape, slide) -> bool:
    """
    Determine if an image is likely to be meaningful content rather than decorative.
    
    Args:
        shape: The shape containing the image
        slide: The slide containing the shape
        
    Returns:
        bool: True if the image is likely meaningful, False otherwise
    """
    if not hasattr(shape, "image"):
        return False
        
    # 1. Basic size checks - filter out very small images
    try:
        if shape.width < MIN_IMAGE_WIDTH or shape.height < MIN_IMAGE_HEIGHT:
            return False  # Too small, likely an icon or bullet
    except Exception as e:
        print(f"Warning: Could not check image size: {str(e)}")
        return False  # If we can't check size, better to skip
        
    # 2. Check for proximity to text (images near text are more likely to be meaningful)
    try:
        has_nearby_text = False
        for other_shape in slide.shapes:
            if hasattr(other_shape, "text_frame") and other_shape.text.strip():
                # Consider image meaningful if there's text content on the same slide
                has_nearby_text = True
                break
    except Exception as e:
        print(f"Warning: Could not check text proximity: {str(e)}")
        has_nearby_text = True  # Default to keeping the image if we can't check
    
    # 3. Check alt text (if available)
    try:
        if hasattr(shape, "alt_text") and shape.alt_text:
            alt_text = shape.alt_text.lower()
            # Skip if alt text suggests decorative content
            if any(term in alt_text for term in ["background", "logo", "icon", "decoration"]):
                return False
            # Keep if alt text is substantial
            if len(alt_text) > 10:
                return True
    except Exception as e:
        print(f"Warning: Could not check alt text: {str(e)}")
    
    # 4. Shape type check (if available)
    try:
        if hasattr(shape, "shape_type"):
            # Skip certain shape types that are typically decorative
            if shape.shape_type in [MSO_SHAPE_TYPE.PICTURE, MSO_SHAPE_TYPE.PLACEHOLDER]:
                return has_nearby_text  # Only keep if there's nearby text
    except Exception as e:
        print(f"Warning: Could not check shape type: {str(e)}")
    
    return has_nearby_text  # Default to text proximity as main criterion

def extract_tables_from_slide(slide) -> List[Dict[str, Any]]:
    """Extract tables from a slide with their structure preserved."""
    tables = []
    for shape in slide.shapes:
        if shape.has_table:
            table = shape.table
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

def extract_images_from_pptx(file_path: str, output_dir: str) -> List[Dict]:
    """Extract meaningful images from a PPTX file."""
    os.makedirs(output_dir, exist_ok=True)
    prs = Presentation(file_path)
    doc_name = os.path.splitext(os.path.basename(file_path))[0]
    images = []
    
    for slide_num, slide in enumerate(prs.slides, 1):
        for shape_num, shape in enumerate(slide.shapes, 1):
            # Only process meaningful images
            if not is_meaningful_image(shape, slide):
                continue
                
            try:
                # Get image data
                image = shape.image
                image_bytes = image.blob
                image_ext = f".{image.ext}"
                
                # Generate unique filename
                from datetime import datetime
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                image_filename = f"{doc_name}_slide{slide_num}_{timestamp}_{shape_num}{image_ext}"
                image_path = os.path.join(output_dir, image_filename)
                
                # Save the image
                with open(image_path, "wb") as img_file:
                    img_file.write(image_bytes)
                
                # Record image metadata
                images.append({
                    "path": image_path,
                    "slide": slide_num,
                    "index": shape_num,
                    "extension": image_ext,
                    "source_doc": file_path,
                    "source_type": "pptx",
                    "width": shape.width,
                    "height": shape.height,
                    "alt_text": shape.alt_text if hasattr(shape, "alt_text") else None
                })
            except Exception as e:
                print(f"Error extracting image from slide {slide_num}, shape {shape_num}: {str(e)}")
                continue
    
    return images

def extract_slide_content(slide) -> Dict[str, Any]:
    """Extract text content and metadata from a slide."""
    content = {
        "title": slide.shapes.title.text if slide.shapes.title else "",
        "content": [],
        "notes": slide.notes_slide.notes_text_frame.text if slide.has_notes_slide else "",
        "layout": slide.slide_layout.name
    }
    
    for shape in slide.shapes:
        if shape.has_text_frame:
            text = shape.text_frame.text.strip()
            if text and shape != slide.shapes.title:  # Skip title as it's already captured
                content["content"].append({
                    "type": "text",
                    "text": text,
                    "level": shape.text_frame.paragraphs[0].level if shape.text_frame.paragraphs else 0
                })
    
    return content

def load_pptx_as_langchain_docs(file_path: str) -> List[Document]:
    """
    Load a PPTX file and return a list of LangChain Document objects with preserved structure.
    
    Args:
        file_path (str): Path to the PPTX file to process.
        
    Returns:
        List[Document]: List of LangChain Document objects containing structured content and image analysis.
    """
    docs = []
    prs = Presentation(file_path)
    
    # Process each slide
    for slide_num, slide in enumerate(prs.slides, 1):
        # 1. Extract slide content (text and metadata)
        slide_content = extract_slide_content(slide)
        
        # Create document for slide title and content
        title_doc = Document(
            page_content=slide_content["title"],
            metadata={
                "source": file_path,
                "file_type": "pptx",
                "content_type": "slide_title",
                "slide_number": slide_num,
                "layout": slide_content["layout"]
            }
        )
        docs.append(title_doc)
        
        # Add slide content
        for content_block in slide_content["content"]:
            docs.append(Document(
                page_content=content_block["text"],
                metadata={
                    "source": file_path,
                    "file_type": "pptx",
                    "content_type": "slide_content",
                    "slide_number": slide_num,
                    "content_level": content_block["level"],
                    "layout": slide_content["layout"]
                }
            ))
        
        # Add slide notes if present
        if slide_content["notes"]:
            docs.append(Document(
                page_content=slide_content["notes"],
                metadata={
                    "source": file_path,
                    "file_type": "pptx",
                    "content_type": "slide_notes",
                    "slide_number": slide_num
                }
            ))
        
        # 2. Extract and process tables
        tables = extract_tables_from_slide(slide)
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
                    "file_type": "pptx",
                    "content_type": "table",
                    "slide_number": slide_num,
                    "columns": table["header"]
                }
            ))
    
    # 3. Extract and analyze images
    images = extract_images_from_pptx(file_path, PPTX_IMAGE_DIR)
    image_docs = analyze_images_with_vision_model(images, prompt=VISION_PROMPT)
    
    # Link images to their respective slides
    slide_to_images = {}
    for img_doc in image_docs:
        slide = img_doc.metadata.get("slide")
        slide_to_images.setdefault(slide, []).append(img_doc.metadata.get("image_path"))
    
    # Add image references to text documents
    for doc in docs:
        if "slide_number" in doc.metadata:
            slide_num = doc.metadata["slide_number"]
            if slide_num in slide_to_images:
                doc.metadata["related_images"] = slide_to_images[slide_num]
    
    docs.extend(image_docs)
    return docs

if __name__ == "__main__":
    # Example usage
    import sys
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
        docs = load_pptx_as_langchain_docs(file_path)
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