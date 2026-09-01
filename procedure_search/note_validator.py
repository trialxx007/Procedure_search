import re


def _looks_like_gibberish(text: str) -> bool:
    """Détecte si le texte ressemble à du bruit / caracteres jetables."""
    words = text.split()
    if len(words) < 3:
        return True

    gibberish_count = 0
    for word in words:
        clean = re.sub(r'[^a-zA-ZàâäéèêëïîôùûüÿçœæÀ-ÖØ-öø-ÿ]', '', word)
        if len(clean) == 0:
            continue
        vowels = sum(1 for c in clean.lower() if c in 'aeiouyàâäéèêëïîôùûüÿçœæ')
        consonants = len(clean) - vowels
        if len(clean) <= 2:
            continue
        if vowels == 0 and consonants > 3:
            gibberish_count += 1
        elif consonants > 0 and vowels / max(consonants, 1) < 0.15:
            gibberish_count += 1
        elif re.match(r'^(.)\1{2,}', clean):
            gibberish_count += 1

    return gibberish_count > len(words) * 0.5


def validate_note(title: str, content: str) -> tuple[bool, str]:
    """Validation d'une note. Retourne (valide, message_erreur)."""
    title = title.strip()
    content = content.strip()

    if len(title) < 2:
        return False, "Le titre doit faire au moins 2 caractères."

    if len(title) > 200:
        return False, "Le titre est trop long (max 200 caractères)."

    if len(content) < 15:
        return False, "Le contenu est trop court (minimum 15 caractères)."

    if len(content) > 10000:
        return False, "Le contenu est trop long (max 10 000 caractères)."

    words = content.split()
    if len(words) < 5:
        return False, "Le contenu doit contenir au moins 5 mots."

    if re.search(r'(javascript|<script|<img|onerror)', content, re.IGNORECASE):
        return False, "Le contenu contient des caractères interdits."

    if _looks_like_gibberish(content):
        return False, "Le contenu ne semble pas contenir de texte lisible. Veuillez écrire une note valide."

    return True, ""
