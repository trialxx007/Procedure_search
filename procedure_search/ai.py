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
    """Détecte le type de question : A=définition, B=procédure, C=acteurs."""
    q = question.lower().strip()
    q_clean = q.replace('?', '').replace('!', '').replace('.', '').strip()
    words = q_clean.split()

    # --- Type A : définition simple ---
    type_a = [
        "c'est quoi", "cest quoi", "c quoi", "keske",
        "que signifie", "definition", "définition",
        "qu'est-ce", "qu'est ce", "quest ce", "qu'est-ce que", "qu'est ce que",
        "sigle", "veut dire", "abréviation", "acronyme",
        "donner la definition", "donner la définition",
        "signification de", "sens de",
    ]
    if len(words) <= 7 and any(k in q_clean for k in type_a):
        return "A"

    # --- Type C : acteurs / responsabilités / qui ---
    type_c = [
        "qui", "responsable", "en charge de", "s'occupe", "soccupe",
        "quel acteur", "quel rôle", "qui fait", "qui gère", "qui valide",
        "qui produit", "qui établit", "qui vérifie", "qui contrôle",
        "quel service", "quel département", "quel métier",
    ]
    if any(k in q_clean for k in type_c):
        return "C"

    # --- Type B : procédure / explication ---
    return "B"


def _summarize_history(history: list) -> str:
    """Résume l'historique en 1-2 lignes."""
    if not history or len(history) < 2:
        return ""
    last_q = history[-2].get('content', '') if len(history) >= 2 else ''
    last_a = history[-1].get('content', '') if len(history) >= 1 else ''
    import re
    terms = re.findall(r'\b[A-Z]{2,6}\b', last_a[:500])
    sujet = terms[0] if terms else 'le sujet précédent'
    return f"Sujet en cours : {sujet}. Question liée : {last_q[:80]}"


@lru_cache(maxsize=100)
def _raw_groq_call(question: str, context_text: str, history_summary: str = '', q_type: str = 'B') -> str:
    """Appel API optimisé selon le type de question."""

    if q_type == 'A':
        max_tokens = 220
        temp = 0.0
        prompt = f"""Tu réponds à une question simple de définition. Sois direct et concis.

RÈGLES :
- 1 à 2 phrases maximum. Pas plus.
- Donne la définition brute du terme. Si c'est un sigle, développe-le.
- Pas d'introduction, pas de conclusion, pas de 'voici la définition'.
- Pas de processus, pas d'étapes, pas d'acteurs.

Contexte :
{context_text}

Question : {question}

Réponse (1-2 phrases, directe) :"""

    elif q_type == 'C':
        max_tokens = 600
        temp = 0.1
        prompt = f"""Tu réponds à une question sur les ACTEURS et RESPONSABILITÉS. L'utilisateur veut savoir QUI fait QUOI.

RÈGLES STRICTES :
- NE DÉCRIS AUCUNE ÉTAPE DE PROCESSUS. Pas de 'étape 1', 'ensuite', 'puis'.
- Réponds sous forme de LISTE CLAIRE : chaque acteur + sa responsabilité exacte.
- Si plusieurs acteurs ont un rôle sur le même sujet, distingue-les (qui fait quoi, qui valide, qui contrôle).
- Mentionne les documents que chaque acteur produit ou utilise SI c'est pertinent.
- Sois factuel, précis, basé uniquement sur le contexte fourni.
- Pas d'introduction ni de conclusion.

Contexte documentaire :
{context_text}

Question : {question}

Réponse (liste des acteurs et responsabilités uniquement) :"""

    else:  # Type B
        max_tokens = 1500
        temp = 0.05
        prompt = f"""Tu es un expert en procédures d'entreprise. Tu dois EXPLIQUER le processus de manière claire, pédagogique et structurée.

RÈGLES ABSOLUES :
- NE te contente PAS de lister des acteurs et documents. Explique CE QUI SE PASSE à chaque étape, POURQUOI c'est fait, et COMMENT ça se déroule concrètement.
- Chaque étape doit contenir au moins 2-3 phrases d'explication narrative.
- Mentionne les acteurs ET leur rôle spécifique dans l'étape (pas juste leur nom).
- Mentionne les documents ET à quoi ils servent dans le processus.
- Si tu identifies des points de vigilance, des validations ou des décisions clés, souligne-les.

CONTEXTE RÉCENT : {history_summary if history_summary else 'Nouvelle conversation.'}

EXTRAITS DE PROCÉDURES (sources fiables) :
{context_text}

STRUCTURE DE RÉPONSE ATTENDUE :
1. 📌 Aperçu global (3-4 phrases qui résument le processus dans son ensemble, son objectif et son importance)

2. ⏱️ Déroulement étape par étape :
Pour chaque étape, suis ce format :
   **Étape X : [Nom de l'étape]**
   → **Objectif** : pourquoi cette étape existe, quel est son rôle dans le processus global.
   → **Déroulement** : comment ça se passe concrètement, quelles sont les actions réalisées.
   → **Acteurs impliqués** : qui fait quoi (avec leurs responsabilités spécifiques).
   → **Documents & livrables** : quels documents sont utilisés/produits et à quoi ils servent.
   → **Source** : document de référence.

3. ⚠️ Points de vigilance (si applicable) : validations obligatoires, deadlines, risques à surveiller.

4. 📄 Sources consultées : liste des documents utilisés.

Question de l'utilisateur : {question}

Réponse détaillée :"""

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


def fetch_groq_response(question: str, context_text: str, history_summary: str = '', q_type: str = 'B') -> str:
    future = executor.submit(_raw_groq_call, question, context_text, history_summary, q_type)
    return future.result()


def generate_ai_response_stream(question: str, context_chunks: list, history: list = None):
    q_type = _detect_question_type(question)

    if q_type == 'A':
        n_chunks = 1
        max_chars = 500
    elif q_type == 'C':
        n_chunks = 3
        max_chars = 1200
    else:  # B
        n_chunks = 4
        max_chars = 3000

    chunks_to_use = context_chunks[:n_chunks]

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
