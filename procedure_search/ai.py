from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import time
import random
from config import GROQ_API_KEY
from groq import Groq

client = Groq(api_key=GROQ_API_KEY)
executor = ThreadPoolExecutor(max_workers=30)

GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-70b-versatile",
    "llama-3.3-70b-specdec",
    "mixtral-8x7b-32768",
]


def _detect_question_type(question: str) -> str:
    """Détecte si définition (A) ou procédure (B)."""
    q = question.lower()
    type_a = ["c'est quoi", "que signifie", "définition", "qu'est-ce", "sigle", "veut dire", "abréviation", "quoi", "c quoi"]
    return "A" if any(k in q for k in type_a) else "B"


def _summarize_history(history: list) -> str:
    """
    Résume l'historique en 1-2 lignes au lieu d'envoyer tout le texte brut.
    Ex: "Discussion en cours sur le DTC (Dossier Technique Commercial)."
    """
    if not history or len(history) < 2:
        return ""
    
    # Prend le dernier sujet identifié (dernière question + première ligne de réponse)
    last_q = history[-2].get("content", "") if len(history) >= 2 else ""
    last_a = history[-1].get("content", "") if len(history) >= 1 else ""
    
    # Extrait le premier terme technique majuscule de la réponse (heuristique simple)
    import re
    terms = re.findall(r'\b[A-Z]{2,6}\b', last_a[:500])
    sujet = terms[0] if terms else "le sujet précédent"
    
    return f"Sujet en cours : {sujet}. Question liée : {last_q[:80]}"


@lru_cache(maxsize=100)
def _raw_groq_call(question: str, context_text: str, history_summary: str = "", q_type: str = "B") -> str:
    """
    Appel API optimisé.
    - Type A : prompt court, pas d'historique lourd, 500 tokens max.
    - Type B : prompt structuré, historique résumé, 1500 tokens.
    """
    
    if q_type == "A":
        max_tokens = 500
        temp = 0.0
        # Prompt ultra-court pour les définitions
        prompt = f"""Tu es un glossaire technique. Réponds en 2 phrases maximum avec la source.

Contexte :
{context_text}

Question : {question}
Réponse (2 phrases max + source) :"""
    else:
        max_tokens = 1500
        temp = 0.05
        # Prompt structuré pour les procédures
        prompt = f"""Tu es un expert en procédures d'entreprise. Réponds avec étapes chronologiques, acteurs et sources.

CONTEXTE RÉCENT : {history_summary if history_summary else "Nouvelle conversation."}

EXTRAITS DE PROCÉDURES :
{context_text}

STRUCTURE DE RÉPONSE :
1. 📌 Aperçu (2 phrases)
2. ⏱️ Étapes chronologiques (Acteur, Action, Document, Source)
3. 📄 Sources consultées

Question : {question}
Réponse :"""

    last_error = None

    for model_name in GROQ_MODELS:
        for attempt in range(3):
            try:
                response = client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temp,
                    max_tokens=max_tokens,
                    stream=False,
                )
                return response.choices[0].message.content.strip()

            except Exception as e:
                last_error = e
                err = str(e).lower()
                if "503" in err or "over capacity" in err:
                    time.sleep((2 ** attempt) + random.uniform(0, 1))
                    continue
                elif "429" in err:
                    time.sleep(5 + random.uniform(0, 3))
                    continue
                else:
                    break

    return f"⚠️ Service indisponible. Réessayez dans 30s. (_{str(last_error)[:80]}_)"


def fetch_groq_response(question: str, context_text: str, history_summary: str = "", q_type: str = "B") -> str:
    future = executor.submit(_raw_groq_call, question, context_text, history_summary, q_type)
    return future.result()


def generate_ai_response_stream(question: str, context_chunks: list, history: list = None):
    q_type = _detect_question_type(question)
    
    # Pour Type A : 2 chunks max, texte tronqué à 600 caractères par chunk
    # Pour Type B : 4 chunks, texte complet
    n_chunks = 2 if q_type == "A" else 4
    max_chars = 600 if q_type == "A" else 3000
    
    chunks_to_use = context_chunks[:n_chunks]
    
    context_parts = []
    for item in chunks_to_use:
        chunk = item.get("chunk", {})
        source = chunk.get("source_file", "Inconnu")
        pages = chunk.get("pages", [])
        pages_str = ", ".join(str(p) for p in pages) if isinstance(pages, list) else str(pages)
        text = chunk.get("text", "")[:max_chars]
        context_parts.append(f"'{source}' p.{pages_str}: {text}")
    
    context_text = "\n\n".join(context_parts)
    
    # Historique résumé (économique) au lieu du texte brut complet
    history_summary = _summarize_history(history) if history else ""
    
    answer_text = fetch_groq_response(question, context_text, history_summary, q_type)
    
    words = answer_text.split(" ")
    for i, word in enumerate(words):
        yield word if i == len(words) - 1 else word + " "