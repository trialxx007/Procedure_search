import streamlit as st
from sentence_transformers import SentenceTransformer

from config import INDEX_DIR, EMBEDDING_MODEL_NAME
from indexing import load_index, search
from ai import generate_ai_response

# ============================================================
# RESSOURCES EN CACHE
# ============================================================

@st.cache_resource(show_spinner="Chargement du modèle IA...")
def get_model():
    return SentenceTransformer(EMBEDDING_MODEL_NAME)

@st.cache_resource(show_spinner="Chargement de l'index des procédures...")
def get_index():
    sheets, indexed_chunks, embeddings = load_index(INDEX_DIR)
    return sheets, indexed_chunks, embeddings

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Recherche de procédures",
    page_icon="📋",
    layout="centered",
)

st.title("📋 Recherche de procédures")
st.caption("Posez une question en langage naturel, l'outil retrouve la procédure concernée.")

# ============================================================
# CHARGEMENT ET VÉRIFICATION
# ============================================================

model = get_model()
sheets, indexed_chunks, embeddings = get_index()

if not indexed_chunks:
    st.warning(
        "Aucune procédure n'est encore indexée. "
        "Lancez d'abord l'indexation (via main.py) avant d'utiliser cette interface."
    )
    st.stop()

st.caption(f"{len(sheets)} procédures indexées, {len(indexed_chunks)} extraits disponibles.")

# ============================================================
# BARRE DE RECHERCHE
# ============================================================

question = st.text_input(
    "Votre question",
    placeholder="Ex : comment gérer un point client ?",
)

lancer_recherche = st.button("Rechercher", type="primary")

THRESHOLD = 0.25
TOP_N = 4

if lancer_recherche and question.strip():
    with st.spinner("Recherche des extraits pertinents..."):
        results = search(question, indexed_chunks, embeddings, model, top_n=TOP_N)
        relevant_results = [r for r in results if r["score"] >= THRESHOLD]

    if not relevant_results:
        st.error("Aucune procédure ne correspond clairement à votre question.")
    else:
        chunks = [r["chunk"] for r in relevant_results]

        with st.spinner("Rédaction de la réponse..."):
            answer = generate_ai_response(question, chunks)

        st.markdown("### Réponse")
        st.markdown(answer)

        st.markdown("---")
        with st.expander("📚 Sources consultées"):
            seen_sources = set()
            for c in chunks:
                source_file = c.get("source_file", "?")
                pages = ", ".join(str(p) for p in c.get("pages", []))
                source_id = f"{source_file} (page {pages})"
                if source_id not in seen_sources:
                    st.markdown(f"- **{source_file}** — page(s) {pages}")
                    seen_sources.add(source_id)

elif lancer_recherche and not question.strip():
    st.warning("Merci de saisir une question avant de lancer la recherche.")