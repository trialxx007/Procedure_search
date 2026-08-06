from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from config import GROQ_API_KEY
from groq import Groq

client = Groq(api_key=GROQ_API_KEY)
executor = ThreadPoolExecutor(max_workers=30)


@lru_cache(maxsize=100)
def _raw_groq_call(question: str, context_text: str, history_str: str = "") -> str:
    """Appel Groq avec classification automatique (Type A vs Type B) et mémoire conversationnelle."""
    
    prompt = f"""Tu es un assistant expert en procédures d'entreprise et en documentation technique.

HISTORIQUE DE LA CONVERSATION RÉCENTE :
{history_str if history_str else "Aucun historique préalable."}

EXTRAITS DE PROCÉDURES DISPONIBLES (seule source autorisée) :
{context_text}

---

### CONSIGNES STRICTES DE CLASSIFICATION (TYPE A vs TYPE B)

Étape 1 — Détermine le type de la question (en tenant compte de l'historique pour résoudre les pronoms comme "il", "le", "cela") :

#### 🔹 TYPE A : "Définition / Sigle / Notion courte"
*Exemples : "C'est quoi DT ?", "Que signifie DTC ?", "Définition de RI", "Qu'est-ce que le CC ?"*
*Consigne : Ne génère PAS la procédure complète ni les étapes du flux. Sois synthétique.*
*Structure obligatoire pour le Type A :*
1. **📌 [SIGLE OU NOM DU TERME] - Nom complet**
2. **Définition :** Explication factuelle et concise en 1 ou 2 phrases MAXIMUM basées sur les extraits.
3. **🔗 En savoir plus :** [Consulter la procédure / le terme complet](?term=EXACT_TERM)
4. **📄 Source :** *"Nom du fichier.pdf"* (p. X)

#### 🔸 TYPE B : "Explication détaillée / Procédure / Rédaction / Étapes"
*Exemples : "Explique le DTC", "Montre-moi la procédure complète", "Comment rédiger un DTC ?", "Quels sont les chapitres du CC ?", "Et qui le valide ?"*
*Consigne : Restitue fidèlement le déroulement chronologique.*
*Structure obligatoire pour le Type B :*
1. **📌 Aperçu** : Objectif global en 2 phrases.
2. **⏱️ Déroulement chronologique (Qui fait quoi, quand & avec quel document)** :
   - **Étape X : [Titre de l'action]**
     - 👤 **Acteur** : Poste exact en charge.
     - ⚙️ **Action** : Description factuelle.
     - ⏱️ **Quand / Délai** : Moment ou délai imposé.
     - 📄 **Documents** : Entrée / Sortie.
     - 🟡 **Condition** : Règle ou blocage éventuel.
     - *(Source : "Fichier.pdf", p. X)*
3. **📄 Sources consultées** : Liste des fichiers et pages.

---

### RÈGLES DES LIENS ET CONTEXTE

1. **Continuité** : Si l'utilisateur pose une question relative à la précédente (ex: "Et qui le valide ?"), réutilise le sujet identifié dans l'historique (ex: le DTC).
2. **Liens cliquables** : Chaque rôle, document ou sigle réutilisé doit devenir un lien Markdown : `[Terme](?term=Terme)`.

Question actuelle : {question}
Réponse :"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.05,
        max_tokens=1500,
        stream=False,
    )
    return response.choices[0].message.content.strip()


def fetch_groq_response(question: str, context_text: str, history_str: str = "") -> str:
    """Exécute la requête dans un thread dédié."""
    future = executor.submit(_raw_groq_call, question, context_text, history_str)
    return future.result()


def generate_ai_response_stream(question: str, context_chunks: list, history: list = None):
    """Générateur de réponse en streaming avec prise en compte du contexte de conversation."""
    
    # Formater les extraits de recherche
    context_parts = []
    for item in context_chunks:
        chunk = item.get("chunk", {})
        source = chunk.get("source_file", "Inconnu")
        pages_list = chunk.get("pages", [])
        pages_str = ", ".join(str(p) for p in pages_list) if isinstance(pages_list, list) else str(pages_list)
        
        context_parts.append(
            f"--- Document source : '{source}' (Page {pages_str}) ---\n{chunk.get('text', '')}"
        )

    context_text = "\n\n".join(context_parts)

    # Formater les 3 derniers échanges de l'historique pour le prompt
    history_str = ""
    if history:
        recent = history[-6:]
        history_str = "\n".join([f"{msg['role'].upper()}: {msg['content']}" for msg in recent])

    answer_text = fetch_groq_response(question, context_text, history_str)

    words = answer_text.split(" ")
    for i, word in enumerate(words):
        yield word if i == len(words) - 1 else word + " "