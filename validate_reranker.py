import os

# Adjust to your venv site-packages path if needed
base_path = r"C:\document-rag-langchain\venv\Lib\site-packages\langchain_community\document_transformers"
init_path = os.path.join(base_path, "__init__.py")
module_path = os.path.join(base_path, "huggingface_rerank.py")

expected_line = "from .huggingface_rerank import HuggingFaceRerank\n"

# Check if module file exists
if not os.path.exists(module_path):
    print("❌ ERROR: huggingface_rerank.py not found.")
else:
    print("✅ huggingface_rerank.py exists.")

# Check if __init__.py includes the expected import
if not os.path.exists(init_path):
    print("❌ ERROR: __init__.py not found.")
else:
    with open(init_path, "r+", encoding="utf-8") as f:
        lines = f.readlines()
        if any(expected_line.strip() in line for line in lines):
            print("✅ Import already present in __init__.py")
        else:
            print("⚠️ Import missing. Adding it now...")
            f.write("\n" + expected_line)
            print("✅ Import added to __init__.py")
