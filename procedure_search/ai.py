from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from config import GROQ_API_KEY
from groq import Groq

# Client Groq synchrone standard
client = Groq(api_key=GROQ_API_KEY)

# Pool de threads pour gérer les requêtes simultanées
executor = ThreadPoolExecutor(max_workers=30)


@lru_cache(maxsize=100)
def _raw_groq_call(question: str, context_text: str) -> str:
    """Effectue l'appel à l'API Groq avec la structure stricte et la déduction logique."""
    prompt = f"""Tu es un moteur d'analyse logique de procédures d'entreprise.

Voici les extraits de procédures retrouvés dans la base de connaissances :
{context_text}

Consignes STRICTES :
Rédige la réponse en respectant OBLIGATOIREMENT le plan en 4 sections ci-dessous. Ne rajoute AUCUNE phrase d'introduction ni de conclusion.

---

### 1. Définitions & Clarifications
- **Abréviation(s) / Sigle :** Explicite la signification exacte du terme ou de l'acronyme d'après les procédures (ex: DAF = Direction Administrative et Financière, AM = Assistant Merchandiser, OF = Ordre de Fabrication).
- **Ajustement & Cadrage :** Précise brièvement le rôle ou le contexte d'application de ce terme si nécessaire.

### 2. Personnes & Rôles concernés
*(Si la question est une SIMPLE demande de définition ou de vocabulaire, indique "Non applicable (question de définition)" dans cette section et dans la section 3).*
- 🛠️ **Exécutant (Qui fait / saisit l'action) :** Indique le POSTE précis ou le rôle qui réalise/prépare l'action (ex: *Comptable*, *Opérateur*, *Resp Fini*). Ne mets PAS un nom de service global.
- ✅ **Vérificateur / Approbateur (Qui contrôle et valide) :** Indique qui valide ou approuve (ex: *DAF*, *DG*, *Chef de projet*).
- 👁️ **Services Concernés / Destinataires :** Indique les services ou rôles informés qui assurent le suivi.

### 3. Étapes à suivre (Synthèse)
*(Si la question est une simple demande de définition, indique "Non applicable").*
Rédige des étapes CHRONOLOGIQUES et concises. Si le processus s'étale sur le cycle complet, classe les étapes selon les 3 phases principales (si elles s'appliquent) :
- **Phase 1 : Analyse de dossier**
- **Phase 2 : Développement**
- **Phase 3 : Production / Exécution**
*(Si la découpe en 3 phases n'est pas pertinente pour ce sujet, présente simplement une liste chronologique numérotée : 1., 2., 3.).*

### 4. Pour plus d'informations
- Indique simplement : *"Veuillez consulter la/les procédure(s) suivante(s) :"* suivi du/des nom(s) exact(s) des fichiers PDF sources présents dans le texte.

---

Règles de bon sens :
1. Ne crée PAS de fausses étapes de procédure illogiques (ex: "La comptabilité valide auprès de la DAF"). L'exécutant prépare/saisit, l'approbateur valide.
2. Si les extraits proviennent de fichiers différents, recoupe les informations pour reconstituer la séquence logique globale.

Question de l'utilisateur : {question}
Réponse :"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,  # Garde un raisonnement strict et direct
        max_tokens=750,   # Parfait pour le quota gratuit Groq
        stream=False,
    )
    return response.choices[0].message.content.strip()


def fetch_groq_response(question: str, context_text: str) -> str:
    """Exécute la requête dans un thread séparé pour ne pas bloquer les autres utilisateurs."""
    future = executor.submit(_raw_groq_call, question, context_text)
    return future.result()


def generate_ai_response_stream(question, context_chunks):
    """Génère le flux de mots pour Streamlit."""
    context_text = "\n\n".join([
        f"--- Document source : '{c['chunk'].get('source_file', 'Inconnu')}'"
        f" (Page {c['chunk'].get('pages', '?')}) ---\n{c['chunk']['text']}"
        for c in context_chunks
    ])

    answer_text = fetch_groq_response(question, context_text)

    words = answer_text.split(" ")
    for i, word in enumerate(words):
        yield word if i == len(words) - 1 else word + " "