import base64
import json
import os
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer

from ai import generate_ai_response_stream
from config import EMBEDDING_MODEL_NAME, INDEX_DIR
from indexing import search_chunks

# 1. Configuration de la page en mode sombre natif
st.set_page_config(
    page_title="Recherche de Procédures",
    page_icon="assets/logodef.png",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def get_base64_image(image_path):
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode("utf-8")


logo_base64 = (
    get_base64_image("assets/logodef.png")
    if os.path.exists("assets/logodef.png")
    else ""
)

# 2. CSS Normalisé (Nettoyage complet des fonds blancs et des contrastes)
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    /* MASQUAGE DES ÉLÉMENTS PARASITES DE STREAMLIT */
    header, [data-testid="stHeader"], footer, [data-testid="stStatusWidget"] {{ 
        display: none !important; 
    }}

    /* FORCE LE FOND SOMBRE SUR LE CONTENEUR BAS/PIED DE PAGE (ELIMINE LE FOND BLANC EN BAS) */
    html, body, .stApp, [data-testid="stAppViewContainer"],
    section[data-testid="stBottom"],
    div[data-testid="stBottom"],
    div[data-testid="stBottomBlockContainer"],
    div[class*="st-emotion-cache"] {{
        background-color: #0F172A !important;
        background: #0F172A !important;
        border: none !important;
        box-shadow: none !important;
        color: #F8FAFC !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }}

    .block-container {{
        padding-top: 3rem;
        padding-bottom: 5rem;
        max-width: 760px;
        margin: 0 auto;
    }}

    .hero-container {{
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        margin-bottom: 2rem;
    }}

    .hero-container img {{
        width: 68px;
        height: 68px;
        object-fit: contain;
        margin-bottom: 1rem;
        border-radius: 16px;
        box-shadow: 0 0 30px rgba(59, 130, 246, 0.2);
    }}

    .hero-container h1 {{
        margin: 0;
        font-size: 36px;
        font-weight: 700;
        color: #FFFFFF !important;
    }}

    /* BARRE DE RECHERCHE NORMALISÉE */
    div[data-testid="stChatInput"] {{
        max-width: 720px !important;
        margin: 1.5rem auto !important;
    }}

    div[data-testid="stChatInput"] > div {{
        background-color: #1E293B !important;
        border: 1px solid #334155 !important;
        border-radius: 9999px !important;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3) !important;
        height: 56px !important;
        padding: 0 12px 0 20px !important;
    }}

    div[data-testid="stChatInput"] textarea {{
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        background-color: transparent !important;
        font-size: 16px !important;
    }}

    div[data-testid="stChatInput"] textarea::placeholder {{
        color: #94A3B8 !important;
        -webkit-text-fill-color: #94A3B8 !important;
    }}

    /* BOUTON D'ENVOI FLÈCHE BLEUE */
    div[data-testid="stChatInputSubmitButton"] button {{
        background-color: transparent !important;
        border: none !important;
    }}

    div[data-testid="stChatInputSubmitButton"] svg {{
        fill: #3B82F6 !important;
        color: #3B82F6 !important;
    }}

    /* TEXTES ET EXTRAITS */
    .stMarkdown, p, span, h1, h2, h3, h4 {{
        color: #F8FAFC !important;
    }}

    div[data-testid="stNotification"] {{
        background-color: #1E293B !important;
        border: 1px solid #334155 !important;
        color: #E2E8F0 !important;
        border-radius: 10px !important;
    }}

    div[data-testid="stNotification"] p {{
        color: #E2E8F0 !important;
    }}

    div[data-testid="stExpander"] {{
        background-color: #1E293B !important;
        border: 1px solid #334155 !important;
        border-radius: 10px !important;
    }}
    </style>

    <div class="hero-container">
        {f'<img src="data:image/png;base64,{logo_base64}">' if logo_base64 else ''}
        <h1>Assistant Procédures</h1>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_resources():
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    sheets_path = os.path.join(INDEX_DIR, "sheets.json")
    chunks_path = os.path.join(INDEX_DIR, "chunks.json")
    embeddings_path = os.path.join(INDEX_DIR, "embeddings.npy")

    if not (
        os.path.exists(sheets_path)
        and os.path.exists(chunks_path)
        and os.path.exists(embeddings_path)
    ):
        return None, None, None, None

    with open(sheets_path, "r", encoding="utf-8") as f:
        sheets = json.load(f)
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    embeddings = np.load(embeddings_path)

    return model, sheets, chunks, embeddings


model, sheets, chunks, embeddings = load_resources()


@st.cache_data(ttl=3600, show_spinner=False)
def cached_search(_model, question, _chunks, _embeddings, top_k=4):
    return search_chunks(question, _chunks, _embeddings, _model, top_k=top_k)


if chunks is None:
    st.error(
        "⚠️ L'index n'existe pas encore ! Veuillez exécuter `python main.py` dans"
        " le terminal pour générer la base de connaissances."
    )
    st.stop()

# Champ de recherche
question = st.chat_input("Posez votre question sur les procédures...")

# Traitement du résultat
if question and question.strip():
    with st.spinner("Recherche des passages pertinents..."):
        relevant_chunks = cached_search(
            model, question, chunks, embeddings, top_k=4
        )

    if not relevant_chunks:
        st.warning("Aucune information pertinente trouvée dans les procédures.")
    else:
        st.subheader("💡 Réponse de l'assistant")
        st.write_stream(generate_ai_response_stream(question, relevant_chunks))

        with st.expander("📚 Voir les extraits de procédures utilisés"):
            for item in relevant_chunks:
                chunk = item["chunk"]
                source_file = chunk.get("source_file", "Inconnu")
                pages_list = chunk.get("pages", [])
                pages_str = (
                    ", ".join(str(p) for p in pages_list)
                    if pages_list
                    else "?"
                )

                st.markdown(
                    f"**Document :** `{source_file}` (Page(s) : {pages_str}) —"
                    f" *Score : {item['score']:.2f}*"
                )
                clean_display_text = chunk["text"].replace("\n", " ").strip()
                st.info(clean_display_text)
                st.divider()