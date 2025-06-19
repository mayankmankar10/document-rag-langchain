from typing import List, Dict
from langchain_core.documents import Document
from langchain.tools import Tool
from vision.openai import OpenAIVisionModel
from dotenv import load_dotenv

load_dotenv()

VISION_PROMPT = (
    "You are an expert visual analyst AI. Carefully examine the image and provide the following:\n"
    "1. A detailed description of the visual content.\n"
    "2. Identify and extract any tables (include headers and rows as structured text).\n"
    "3. Identify any charts or graphs and describe what they represent (include axes, labels, trends, and key insights).\n"
    "4. Identify and explain any flowcharts or process diagrams (step-by-step logic).\n"
    "5. Summarize all key takeaways, insights, or conclusions derived from the image content.\n"
    "Ensure all output is cleanly structured and suitable for saving into a document chunk for later reference or semantic retrieval."
)

def analyze_images_with_vision_model(images: List[Dict], prompt: str = VISION_PROMPT) -> List[Document]:
    """
    Analyze a list of images using the vision model and return LangChain Document objects.
    
    Args:
        images (List[Dict]): List of image metadata dictionaries from image_extractor
        prompt (str): Prompt to send to the vision model
        
    Returns:
        List[Document]: List of LangChain Document objects containing image analysis
    """
    vision_model = OpenAIVisionModel()
    docs = []
    
    for img in images:
        try:
            # Use the 'path' key from image_extractor
            insight = vision_model.analyze_image(img["path"], prompt)
            docs.append(Document(
                page_content=insight,
                metadata={
                    "source": img["source_doc"],
                    "file_type": img["source_type"],
                    "content_type": "image_analysis",
                    "image_path": img["path"],
                    "image_index": img["index"],
                    "image_extension": img["extension"]
                }
            ))
        except Exception as e:
            print(f"Error analyzing image {img.get('path')}: {str(e)}")
            continue
    
    return docs

vision_tool = Tool(
    name="VisionAnalyzer",
    func=lambda images, prompt=VISION_PROMPT: analyze_images_with_vision_model(images, prompt=prompt),
    description="Extracts insights from images using a pluggable vision model."
) 