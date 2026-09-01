import re
import unicodedata
import pytesseract
import cv2
import numpy as np
from pdf2image import convert_from_path
from config import POPPLER_BIN, PYTESSERACT_CMD


def preprocess_for_ocr(pil_image):
    """Améliore le contraste pour un meilleur OCR (version allégée en mémoire)."""
    img = np.array(pil_image)
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        gray = img

    # Seuillage Otsu binaire (léger, sans débruitage coûteux)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return thresh


if PYTESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = PYTESSERACT_CMD


def extract_text_ocr(pdf_path, lang="fra"):
    """Convertit chaque page du PDF en image et lance l'OCR,
    page par page pour limiter la consommation mémoire.

    Version allégée : DPI réduit et prétraitement simplifié pour éviter
    les crashs OOM (Out Of Memory) sur les PDFs volumineux/scanés.
    """
    from pdf2image import pdfinfo_from_path

    try:
        info = pdfinfo_from_path(pdf_path, poppler_path=POPPLER_BIN)
        n_pages = int(info.get("Pages", 1) or 1)
    except Exception:
        n_pages = 1

    full_text = ""
    # DPI réduit : 4x moins de pixels => 4x moins de RAM, OCR plus rapide
    dpi = 160

    for page_num in range(1, n_pages + 1):
        try:
            page_images = convert_from_path(
                pdf_path,
                poppler_path=POPPLER_BIN,
                first_page=page_num,
                last_page=page_num,
                dpi=dpi,
            )
            if not page_images:
                continue
            image = preprocess_for_ocr(page_images[0])
            page_text = pytesseract.image_to_string(
                image, lang=lang, config="--psm 6 --oem 3"
            )
            full_text += f"\n[PAGE_{page_num}]\n{page_text}\n"
        except Exception:
            continue

    return full_text


def normalize_text(text):
    """Supprime les accents (uniquement pour le matching regex, pas l'affichage)."""
    text_nfd = unicodedata.normalize('NFD', text)
    return ''.join(c for c in text_nfd if unicodedata.category(c) != 'Mn')


def clean_ocr_text(text):
    """Nettoie les erreurs classiques et bruits de scan Tesseract."""
    if not text:
        return ""

    # 1. Puces spéciales → espace
    text = re.sub(r"[•▪■◆–—►▸→]", " ", text)

    # 2. Apostrophes et guillemets bizarres
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')

    # 3. Règles OCR spécifiques
    text = re.sub(r'(Qui|Quand|Comment)\s+e\s+_*', r'\1 : ', text)
    text = re.sub(r'(?m)^\s*e\s+_*', '- ', text)
    text = re.sub(r'\.\s+e\s+_*', '.\n- ', text)

    # 4. Correction mots tronqués
    text = re.sub(r"\b['\u2019]adre\b", "cadre", text, flags=re.IGNORECASE)

    # 5. Suppression bruit de fond
    text = re.sub(r'[\+\*\_\|\=\~]{2,}', ' ', text)
    text = re.sub(r'^\s*[\+\-\*]\s*__?', '- ', text, flags=re.MULTILINE)

    # 6. Mots coupés avec tiret en fin de ligne
    text = re.sub(r'(\w+)-\n(\w+)', r'\1\2', text)

    # 7. Phrases coupées par retour à la ligne
    text = re.sub(r'(?<!\n)\n(?=[a-zàâçéèêëîïôûùü])', ' ', text)

    # 8. Espaces et retours consécutifs
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()
