import re
import unicodedata
import pytesseract
from pdf2image import convert_from_path
from config import POPPLER_BIN

def extract_text_ocr(pdf_path, lang="fra"):
    """
    Converts each PDF page to an image and runs OCR on it.
    Inserts a [PAGE_n] marker before each page's text so we can
    later trace back which page a piece of text came from.
    """
    # Tell convert_from_path to use the POPPLER_BIN variable you defined at the top
    page_images = convert_from_path(pdf_path, poppler_path=POPPLER_BIN)
    
    full_text = ""
    for i, image in enumerate(page_images, start=1):
        page_text = pytesseract.image_to_string(image, lang=lang)
        full_text += f"\n[PAGE_{i}]\n{page_text}\n"
    return full_text

def normalize_text(text):
    """Removes accents (used only for regex matching, not for display)."""
    text_nfd = unicodedata.normalize('NFD', text)
    return ''.join(c for c in text_nfd if unicodedata.category(c) != 'Mn')

def clean_ocr_text(text):
    """Nettoie les erreurs classiques de l'OCR pour rendre le texte plus propre."""
    # 1. Corrige les "Qui e", "Quand e", "Comment e" en "Qui :", etc.
    text = re.sub(r'(Qui|Quand|Comment)\s+e\s+_*', r'\1 : ', text)
    
    # 2. Transforme les "e" ou "e _" en début de ligne en vrais tirets "-"
    text = re.sub(r'(?m)^\s*e\s+_*', '- ', text)
    
    # 3. Transforme les "e" collés après un point en une nouvelle ligne avec tiret
    text = re.sub(r'\.\s+e\s+_*', '.\n- ', text)
    
    # 4. Répare les phrases coupées en deux par un retour à la ligne
    # (Si un saut de ligne est suivi d'une lettre minuscule, on le remplace par un espace)
    text = re.sub(r'\n(?=[a-zàâçéèêëîïôûùü])', ' ', text)
    
    return text