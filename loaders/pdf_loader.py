# To run: python3 -m loaders.pdf_loader from the project root
import os
from typing import List
from langchain_community.document_loaders import PDFPlumberLoader
from langchain_core.documents import Document
from dotenv import load_dotenv
from loaders.image_extractor import extract_images_from_pdf
from tools.vision_tool import analyze_images_with_vision_model, VISION_PROMPT

load_dotenv()

PDF_IMAGE_DIR = "pdf_images"
os.makedirs(PDF_IMAGE_DIR, exist_ok=True)

def load_pdf_as_langchain_docs(file_path: str) -> List[Document]:
    # Text and tables
    loader = PDFPlumberLoader(file_path)
    text_docs = loader.load()
    # Images (generic extraction)
    images = extract_images_from_pdf(file_path, PDF_IMAGE_DIR)
    image_docs = analyze_images_with_vision_model(images, prompt=VISION_PROMPT)
    # Link images to text chunks by page_number
    page_to_images = {}
    for img_doc in image_docs:
        page = img_doc.metadata.get("page_number")
        page_to_images.setdefault(page, []).append(img_doc.metadata.get("image_path"))
    for doc in text_docs:
        page = doc.metadata.get("page", doc.metadata.get("page_number"))
        if page in page_to_images:
            doc.metadata["related_images"] = page_to_images[page]
    return text_docs + image_docs

def test_pdf_loader():
    sample_path = "sample.pdf"  # Place a sample PDF in the project root for testing
    print(f"Testing LangChain-compatible PDF loader with vision insights: {sample_path}")
    if not os.path.isfile(sample_path):
        print("[Test Skipped] sample.pdf not found.")
        return
    docs = load_pdf_as_langchain_docs(sample_path)
    print(f"Loaded {len(docs)} Document objects.")
    for doc in docs[:3]:
        print("---\nMetadata:", doc.metadata)
        print("Content (first 300 chars):", doc.page_content[:300])
    print(docs)

if __name__ == "__main__":
    test_pdf_loader() 