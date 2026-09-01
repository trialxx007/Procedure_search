import re
from ocr import normalize_text

PAGE_MARKER_PATTERN = re.compile(r'\[PAGE_(\d+)\]')

def get_page_markers(text):
    """Returns a list of (position, page_number) for every [PAGE_n] marker found."""
    return [(m.start(), int(m.group(1))) for m in PAGE_MARKER_PATTERN.finditer(text)]


def find_page_at_position(position, page_markers, default=1):
    """Given a character position in the text, finds which page it belongs to."""
    page = default
    for marker_pos, page_num in page_markers:
        if marker_pos <= position:
            page = page_num
        else:
            break
    return page

def split_into_sheets(full_text):
    """
    Splits the full OCR text into individual sheets ("fiches"), based on
    the "FICHE DESCRIPTIVE DE PROCEDURE" marker. Each sheet also records
    the PDF page on which it starts.
    """
    normalized = normalize_text(full_text)
    marker_re = re.compile(r'FICHE DESCRIPTIVE DE PROCEDURE', re.IGNORECASE)
    positions = [m.start() for m in marker_re.finditer(normalized)]

    if not positions:
        # Aucun marqueur de fiche trouvé : le document n'est pas au format
        # "FICHE DESCRIPTIVE DE PROCEDURE" (annexe, affichage, fiche technique,
        # enregistrement, etc.). On l'indexe quand même comme une seule sheet.
        page_markers = get_page_markers(full_text)
        start_page = find_page_at_position(0, page_markers)
        return [{"text": full_text.strip(), "start_page": start_page}]

    page_markers = get_page_markers(full_text)

    sheets = []
    for i, start in enumerate(positions):
        end = positions[i + 1] if i + 1 < len(positions) else len(normalized)
        sheet_text = full_text[start:end].strip()
        start_page = find_page_at_position(start, page_markers)
        sheets.append({"text": sheet_text, "start_page": start_page})

    return sheets

def guess_title(sheet_text):
    """
    Simple heuristic: the title is the first meaningful line that isn't
    the marker itself, a page marker, or a bare 'Code : ...' line.
    """
    lines = [l.strip() for l in sheet_text.split("\n") if l.strip()]
    for line in lines:
        if PAGE_MARKER_PATTERN.match(line):
            continue
        l_norm = normalize_text(line).upper()
        if "FICHE DESCRIPTIVE" in l_norm:
            continue
        if l_norm.startswith("CODE"):
            continue
        if len(line) > 5:
            return line
    return "Unknown title"

def split_into_sentences_with_pages(sheet_text, start_page):
    """
    Splits a sheet's text into (sentence, page_number) pairs.
    Page markers inside the text update the "current page" as we go,
    so each sentence is tagged with the page it actually came from.
    """
    tokens = re.split(r'(\[PAGE_\d+\])', sheet_text)
    current_page = start_page
    sentences = []

    for token in tokens:
        marker_match = PAGE_MARKER_PATTERN.match(token)
        if marker_match:
            current_page = int(marker_match.group(1))
            continue

        raw_sentences = re.split(r'(?<=[.!?])\s+', token)
        for s in raw_sentences:
            s = s.strip()
            if s:
                sentences.append((s, current_page))

    return sentences


def group_sentences_into_chunks(sentences, max_words=120):
    """
    Groups whole sentences together up to ~max_words per chunk.
    A sentence is never split across two chunks. Each chunk keeps
    track of the range of pages it spans.
    """
    chunks = []
    current_sentences = []
    current_word_count = 0
    current_pages = set()

    for sentence, page in sentences:
        word_count = len(sentence.split())

        if current_word_count + word_count > max_words and current_sentences:
            chunks.append({
                "text": " ".join(current_sentences),
                "pages": sorted(current_pages),
            })
            current_sentences = []
            current_word_count = 0
            current_pages = set()

        current_sentences.append(sentence)
        current_word_count += word_count
        current_pages.add(page)

    if current_sentences:
        chunks.append({
            "text": " ".join(current_sentences),
            "pages": sorted(current_pages),
        })

    return chunks