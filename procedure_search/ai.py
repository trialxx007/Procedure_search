from groq import Groq
from config import GROQ_API_KEY

client = Groq(api_key=GROQ_API_KEY)

from groq import Groq
from config import GROQ_API_KEY

client = Groq(api_key=GROQ_API_KEY)

def generate_ai_response(question, context_chunks):
    """Envoie les extraits trouvés à Groq pour rédiger une réponse structurée."""
    contexte = ""
    for i, chunk in enumerate(context_chunks, start=1):
        contexte += f"\n--- Extrait #{i} (Source: {chunk.get('source_file')}, Page {chunk.get('pages')}) ---\n"
        contexte += chunk["text"] + "\n"

    prompt = f"""Tu es un assistant RH / Qualité bienveillant et professionnel.
Ta mission est de répondre à la question de l'utilisateur en te basant UNIQUEMENT sur les extraits de procédures fournis ci-dessous.

Règles de rédaction :
1. Sois clair, concis et direct. Donne la réponse principale dès la première phrase.
2. Formate la réponse proprement (puces, gras si besoin).
3. N'invente AUCUNE information qui n'est pas dans le texte.
4. Si la réponse n'est pas dans les extraits, dis simplement que la procédure ne le précise pas.

Question : {question}

Extraits des documents :
{contexte}
"""

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Erreur lors de la communication avec l'API Groq : {e}"