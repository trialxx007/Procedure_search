import os
import sys
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL")

PYTESSERACT_CMD = os.getenv("TESSERACT_CMD")
POPPLER_BIN = os.getenv("POPPLER_BIN")

PDF_FOLDER = os.getenv("PDF_FOLDER")
INDEX_DIR = os.getenv("INDEX_DIR")

# Validation des variables critiques
_missing = []
if not GROQ_API_KEY:
    _missing.append("GROQ_API_KEY")
if not EMBEDDING_MODEL_NAME:
    _missing.append("EMBEDDING_MODEL")
if not PDF_FOLDER:
    _missing.append("PDF_FOLDER")
if not INDEX_DIR:
    _missing.append("INDEX_DIR")

if _missing:
    print(f"[ERREUR] Variables d'environnement manquantes : {', '.join(_missing)}", file=sys.stderr)
    print("Vérifiez votre fichier .env ou les variables Docker.", file=sys.stderr)
    sys.exit(1)

# Tesseract : ne PAS écraser si None (laisser pytesseract utiliser le PATH système)
if PYTESSERACT_CMD:
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = PYTESSERACT_CMD
