from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import time
import random
import re
from config import GROQ_API_KEY
from groq import Groq

client = Groq(api_key=GROQ_API_KEY)
executor = ThreadPoolExecutor(max_workers=30)

GROQ_MODELS = [
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-120b",
]


def _detect_question_type(question: str) -> str:
    q = question.lower().strip()
    q_clean = q.replace('?', '').replace('!', '').replace('.', '').replace("'", "'").strip()
    words = q_clean.split()

    type_a = [
        "c'est quoi", "cest quoi", "c quoi", "keske",
        "que signifie", "definition", "d\u00e9finition",
        "qu'est-ce", "qu'est ce", "quest ce",
        "sigle", "veut dire", "abr\u00e9viation", "acronyme",
        "donner la definition", "donner la d\u00e9finition",
        "signification de", "sens de", "signification",
    ]
    if len(words) <= 7 and any(k in q_clean for k in type_a):
        return "A"

    type_c = [
        "qui ", "responsable", "en charge de", "s'occupe", "soccupe",
        "quel acteur", "quel r\u00f4le", "qui fait", "qui g\u00e8re", "qui valide",
        "qui produit", "qui \u00e9tablit", "qui v\u00e9rifie", "qui contr\u00f4le",
        "quel service", "quel d\u00e9partement", "quel m\u00e9tier",
    ]
    if any(k in q_clean for k in type_c):
        return "C"

    return "B"


def _summarize_history(history: list) -> str:
    if not history or len(history) < 2:
        return ""
    last_q = history[-2].get('content', '') if len(history) >= 2 else ''
    last_a = history[-1].get('content', '') if len(history) >= 1 else ''
    terms = re.findall(r'\b[A-Z]{2,6}\b', last_a[:500])
    sujet = terms[0] if terms else 'le sujet pr\u00e9c\u00e9dent'
    return f"Sujet en cours : {sujet}. Question li\u00e9e : {last_q[:80]}"


@lru_cache(maxsize=100)
def _raw_groq_call(question: str, context_text: str, history_summary: str = '', q_type: str = 'B') -> str:

    if q_type == 'A':
        max_tokens = 200
        temp = 0.0
        prompt = (
            "Tu es un assistant d'entreprise qui donne des définitions précises.\n\n"
            "FORMAT OBLIGATOIRE :\n"
            "### 🔍 Définition\n"
            "- Si c'est un sigle ou une abréviation : d'abord développer les lettres, puis donner le sens.\n"
            "- Réponse en 1 à 2 phrases maximum, directe et claire.\n"
            "- Aucune intro, aucune conclusion, aucune formule de politesse.\n"
            "- Utilise le markdown : **mot clé** en gras si pertinent.\n\n"
            f"Contexte :\n{context_text}\n\n"
            f"Question : {question}\n\n"
            "Réponse :"
        )

    elif q_type == 'C':
        max_tokens = 600
        temp = 0.1
        prompt = (
            "Tu identifies les ACTEURS et leurs RESPONSABILITÉS dans un processus métier.\n\n"
            "FORMAT OBLIGATOIRE :\n"
            "### 👥 Acteurs identifiés\n\n"
            "Pour chaque acteur trouvé :\n"
            "- **👤 Nom de l'acteur ou du service** : description exacte de sa responsabilité\n\n"
            "- Pas d'étapes, pas de processus, pas d'introduction.\n"
            "- Base-toi uniquement sur le contexte fourni.\n"
            "- Si un acteur a plusieurs rôles, liste-les sous le même nom.\n\n"
            f"Contexte :\n{context_text}\n\n"
            f"Question : {question}\n\n"
            "Réponse :"
        )

    else:
        max_tokens = 1500
        temp = 0.05
        prompt = (
            "Tu expliques une procédure d'entreprise de manière claire et structurée.\n\n"
            "FORMAT OBLIGATOIRE (utilise strictement ce squelette markdown) :\n\n"
            "### 🎯 Objectif\n"
            "2-3 phrases sur le but global de la procédure.\n\n"
            "### 📋 Déroulement\n\n"
            "Pour chaque étape :\n"
            "➡️ **Étape X : Titre de l'étape**\n"
            "- Action concrète à réaliser (quoi + comment)\n"
            "- 👤 **Acteur** : rôle et responsabilité\n"
            "- 📄 **Document** : document utilisé ou produit (si applicable)\n\n"
            "### ⚠️ Points de vigilance\n"
            "> Valider les points critiques, risques, délais et contraintes à respecter.\n\n"
            "---\n"
            "_Sources : les références documentaires citées dans la réponse._\n\n"
            "CONSIGNES :\n"
            "- Chaque étape doit être numérotée (Étape 1, Étape 2...)\n"
            "- Les acteurs et documents doivent être en gras avec leur emoji\n"
            "- Ne reinvente pas d'informations, base-toi uniquement sur le contexte\n"
            "- Sois concis mais complet\n\n"
            f"Contexte : {history_summary if history_summary else 'Nouvelle conversation.'}\n\n"
            f"Sources :\n{context_text}\n\n"
            f"Question : {question}\n\n"
            "Réponse :"
        )

    last_error = None

    for model_name in GROQ_MODELS:
        for attempt in range(3):
            try:
                response = client.chat.completions.create(
                    model=model_name,
                    messages=[{'role': 'user', 'content': prompt}],
                    temperature=temp,
                    max_tokens=max_tokens,
                    stream=False,
                )
                content = (response.choices[0].message.content or '').strip()
                # Certains modèles "reasoning" consomment tout leur budget en
                # raisonnement et n'émettent aucun texte visible : on passe au suivant.
                if not content:
                    last_error = RuntimeError(f"{model_name} a renvoyé une réponse vide")
                    break
                return content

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

    return f"### ⚠️ Service temporairement indisponible\n\nLe service de génération est surchargé. Veuillez réessayer dans quelques instants.\n\n> _Erreur technique : {str(last_error)[:80]}_"


def fetch_groq_response(question: str, context_text: str, history_summary: str = '', q_type: str = 'B') -> str:
    future = executor.submit(_raw_groq_call, question, context_text, history_summary, q_type)
    return future.result()


def _reorder_for_sigle(question: str, context_chunks: list, q_type: str):
    """Pour une question de type 'définition de sigle', remonte en tête
    les chunks dont le texte contient le sigle exact (ex: 'AM')."""
    if q_type != 'A' or not context_chunks:
        return context_chunks

    m = re.search(r'\b([A-Z]{2,6})\b', question)
    sigle = m.group(1) if m else None
    if not sigle:
        return context_chunks

    scored = []
    others = []
    for item in context_chunks:
        text = item.get('chunk', {}).get('text', '') or ''
        if re.search(rf'\b{re.escape(sigle)}\b', text) or re.search(rf'\b{re.escape(sigle)}\b', text.upper()):
            scored.append(item)
        else:
            others.append(item)

    return scored + others


def generate_ai_response_stream(question: str, context_chunks: list, history: list = None):
    q_type = _detect_question_type(question)

    if q_type == 'A':
        n_chunks = 1
        max_chars = 400
    elif q_type == 'C':
        n_chunks = 3
        max_chars = 1000
    else:
        n_chunks = 4
        max_chars = 2500

    chunks_to_use = _reorder_for_sigle(question, context_chunks, q_type)[:n_chunks]

    context_parts = []
    for item in chunks_to_use:
        chunk = item.get('chunk', {})
        source = chunk.get('source_file', 'Inconnu')
        pages = chunk.get('pages', [])
        pages_str = ', '.join(str(p) for p in pages) if isinstance(pages, list) else str(pages)
        text = chunk.get('text', '')[:max_chars]
        context_parts.append(f"'{source}' p.{pages_str}: {text}")

    context_text = "\n\n".join(context_parts)

    history_summary = _summarize_history(history) if history else ''

    answer_text = fetch_groq_response(question, context_text, history_summary, q_type)

    words = answer_text.split(' ')
    for i, word in enumerate(words):
        yield word if i == len(words) - 1 else word + ' '
