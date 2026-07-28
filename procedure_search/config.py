import os
import pytesseract
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL")

PYTESSERACT_CMD = os.getenv("TESSERACT_CMD")
POPPLER_BIN = os.getenv("POPPLER_BIN", r"C:/poppler/Library/bin")

pytesseract.pytesseract.tesseract_cmd = PYTESSERACT_CMD

PDF_FOLDER = os.getenv("PDF_FOLDER")
INDEX_DIR = os.getenv("INDEX_DIR")
