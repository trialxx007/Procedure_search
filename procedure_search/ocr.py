import re
import unicodedata
import pytesseract
import cv2
import numpy as np
from pdf2image import convert_from_path
from config import POPPLER_BIN, PYTESSERACT_CMD

def preprocess_for_ocr(pil_image):
    # Conversion Image PIL -> NumPy OpenCV
    img = np.array(pil_image)
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        gray = img

    # Otsu thresholding : élimine complètement les fonds gris/ombragés
    _, thresh = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return thresh

# On s'assure que le chemin de Tesseract est bien appliqué
if PYTESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = PYTESSERACT_CMD


def extract_text_ocr(pdf_path, lang="fra"):
    """
    Convertit chaque page du PDF en image et lance l'OCR dessus.
    Utilise le mode psm 6 pour mieux gérer les tableaux/colonnes de procédures.
    """
    page_images = convert_from_path(pdf_path, poppler_path=POPPLER_BIN)
    
    full_text = ""
    for i, image in enumerate(page_images, start=1):
        # --psm 6 force Tesseract à traiter l'image comme un bloc de texte uniforme (idéal pour les formulaires/docs)
        page_text = pytesseract.image_to_string(image, lang=lang, config="--psm 6")
        full_text += f"\n[PAGE_{i}]\n{page_text}\n"
        
    return full_text


def normalize_text(text):
    """Removes accents (used only for regex matching, not for display)."""
    text_nfd = unicodedata.normalize('NFD', text)
    return ''.join(c for c in text_nfd if unicodedata.category(c) != 'Mn')


def clean_ocr_text(text):

    # Remplace les puces spéciales et puces OCR par des espaces
    text = re.sub(r"[•▪■◆–—]", " ", text)
    # Uniformise les espaces multiples
    text = re.sub(r"\s+", " ", text)
    """Nettoie les erreurs classiques et les bruits de scan Tesseract."""
    if not text:
        return ""

    # 1. Normalisation des apostrophes et guillemets bizarres
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')

    # 2. Vos règles spécifiques déjà en place
    text = re.sub(r'(Qui|Quand|Comment)\s+e\s+_*', r'\1 : ', text)
    text = re.sub(r'(?m)^\s*e\s+_*', '- ', text)
    text = re.sub(r'\.\s+e\s+_*', '.\n- ', text)

    # 3. Correction des fautes récurrentes de mots tronqués en début de mot
    text = re.sub(r"\b['']adre\b", "cadre", text, flags=re.IGNORECASE)

    # 4. Suppression du bruit de fond (+ __, ___, ***, +++)
    text = re.sub(r'[\+\*\_\|\=\~]{2,}', ' ', text)
    text = re.sub(r'^\s*[\+\-\*]\s*__?', '- ', text, flags=re.MULTILINE)

    # 5. Répare les mots coupés avec un tiret en fin de ligne (ex: "procé-\ndure" -> "procédure")
    text = re.sub(r'(\w+)-\n(\w+)', r'\1\2', text)

    # 6. Répare les phrases coupées en deux par un retour à la ligne
    # (Préserve les marqueurs [PAGE_n] et ne touche pas aux lignes commençant par des majuscules ou tirets)
    text = re.sub(r'(?<!\n)\n(?=[a-zàâçéèêëîïôûùü])', ' ', text)

    # 7. Nettoyage des espaces et retours à la ligne consécutifs
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()