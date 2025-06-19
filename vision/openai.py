import os
import base64
import requests
from vision.base import VisionModel
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_VISION_MODEL = "gpt-4o"
VISION_API_URL = "https://api.openai.com/v1/chat/completions"

class OpenAIVisionModel(VisionModel):
    def analyze_image(self, image_path: str, prompt: str) -> str:
        with open(image_path, "rb") as img_file:
            img_b64 = base64.b64encode(img_file.read()).decode("utf-8")
        headers = {
            "Authorization": f"Bearer {OPENAI_API_KEY}",
            "Content-Type": "application/json"
        }
        data = {
            "model": OPENAI_VISION_MODEL,
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}}
                ]}
            ],
            "max_tokens": 512
        }
        try:
            response = requests.post(VISION_API_URL, headers=headers, json=data)
            response.raise_for_status()
            result = response.json()
            return result["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"[OpenAI Vision API Error] {e}")
            return "[OpenAI Vision API Error]" 