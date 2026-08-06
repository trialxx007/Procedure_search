import base64
import json
import os
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer

from ai import generate_ai_response_stream
from config import EMBEDDING_MODEL_NAME, INDEX_DIR
from indexing import (
    add_targeted_note,
    search_chunks,
    update_index,
)

# ============================================================
# CONFIGURATION DE LA PAGE
# ============================================================
st.set_page_config(
    page_title="Assistant Procédures",
    page_icon="assets/logodef.png",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ============================================================
# STYLES CSS RESPONSIVE & CLEAN DARK THEME
# ============================================================
def get_base64_image(image_path):
    if os.path.exists(image_path):
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode("utf-8")
    return ""

logo_base64 = get_base64_image("assets/logodef.png")

st.markdown(
    f"""
    <style>
    /* 1. FOND GLOBAL */
    html, body, .stApp {{
        background-color: #0f172a !important;
        color: #f8fafc !important;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }}

    .block-container {{
        padding-top: 1.5rem !important;
        padding-bottom: 6rem !important;
        max-width: 1000px !important;
        margin: 0 auto !important;
    }}

    /* 2. BOUTON ACCUEIL ANCRÉ DANS L'ANGLE EN HAUT À GAUCHE DE L'ÉCRAN */
    .st-key-btn_home_top {{
        position: fixed !important;
        top: 16px !important;
        left: 20px !important;
        z-index: 999999 !important;
        width: auto !important;
    }}
    .st-key-btn_home_top > button {{
        width: auto !important;
        background-color: #1e293b !important;
        color: #cbd5e1 !important;
        border: 1px solid #334155 !important;
        border-radius: 8px !important;
        padding: 0.4rem 0.9rem !important;
        font-size: 0.85rem !important;
        font-weight: 500 !important;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.4) !important;
        cursor: pointer !important;
    }}
    .st-key-btn_home_top > button:hover {{
        background-color: #334155 !important;
        color: #ffffff !important;
        border-color: #60a5fa !important;
    }}

    /* 3. EN-TÊTE CENTRÉ */
    .hero-container {{
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        gap: 14px !important;
        margin-top: 0.5rem !important;
        margin-bottom: 2.5rem !important;
        width: 100% !important;
    }}
    
    .hero-container h1 {{
        font-size: clamp(1.6rem, 4vw, 2.4rem) !important;
        color: #ffffff !important;
        margin: 0 !important;
        padding: 0 !important;
        font-weight: 700 !important;
    }}

    .hero-container img {{
        width: 44px !important;
        height: 44px !important;
        border-radius: 10px !important;
        object-fit: contain !important;
    }}

    /* 4. CARTES D'ACCUEIL (RÔLES) ET INTERFACE */
    .role-card {{
        background-color: #1e293b !important;
        border: 1px solid #334155 !important;
        border-radius: 16px !important;
        padding: 1.8rem 1.5rem !important;
        text-align: center !important;
        margin-bottom: 1rem !important;
        min-height: 140px !important;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25) !important;
    }}
    .role-card h3 {{
        color: #ffffff !important;
        margin-bottom: 0.5rem !important;
    }}
    .role-card p {{
        color: #94a3b8 !important;
        font-size: 0.9rem !important;
        margin: 0 !important;
    }}

    .stCard {{
        background-color: #1e293b !important;
        border: 1px solid #334155 !important;
        border-radius: 14px !important;
        padding: 1.5rem !important;
        margin-bottom: 1.5rem !important;
    }}

    /* 5. BARRE DE RECHERCHE UNIFIÉE */
    [data-testid="stBottom"],
    [data-testid="stBottom"] *,
    [data-testid="stBottomBlockContainer"],
    [data-testid="stBottomBlockContainer"] *,
    div[data-testid="stChatInputContainer"],
    div[data-testid="stChatInputContainer"] * {{
        background: transparent !important;
        background-color: transparent !important;
        border: none !important;
        box-shadow: none !important;
        outline: none !important;
    }}

    [data-testid="stChatInput"] {{
        background-color: #1e293b !important;
        border: 1px solid #334155 !important;
        border-radius: 14px !important;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4) !important;
    }}

    [data-testid="stChatInput"] textarea {{
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        caret-color: #60a5fa !important;
    }}

    [data-testid="stChatInput"] button {{
        background-color: #2563eb !important;
        color: #ffffff !important;
        border-radius: 8px !important;
    }}

    /* 6. BOUTONS STYLISÉS */
    .stButton > button {{
        background-color: #2563eb !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        padding: 0.6rem 1rem !important;
        width: 100% !important;
    }}
    .stButton > button:hover {{
        background-color: #3b82f6 !important;
    }}

    header, footer, [data-testid="stHeader"] {{ display: none !important; }}
    </style>

    <div class="hero-container">
        <img src="data:image/png;base64,{logo_base64}">
        <h1>Assistant Procédures</h1>
    </div>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# INITIALISATION DU SESSION STATE & MODÈLE
# ============================================================
if "role" not in st.session_state:
    st.session_state.role = None
if "admin_unlocked" not in st.session_state:
    st.session_state.admin_unlocked = False
if "history" not in st.session_state:
    st.session_state.history = []

@st.cache_resource
def get_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL_NAME)

model_embed = get_embedding_model()

# ============================================================
# BOUTON RETOUR ACCUEIL (FIXÉ DANS L'ANGLE EN HAUT À GAUCHE)
# ============================================================
if st.session_state.role is not None:
    if st.button("🏠 Accueil", key="btn_home_top"):
        st.session_state.role = None
        st.session_state.admin_unlocked = False
        st.rerun()

# ============================================================
# ÉCRAN DE SÉLECTION DE RÔLE (CENTRÉ)
# ============================================================
if st.session_state.role is None:
    st.markdown("<br>", unsafe_allow_html=True)
    _, col1, col2, _ = st.columns([0.5, 2, 2, 0.5])
    
    with col1:
        st.markdown(
            """
            <div class="role-card">
                <h3>👤 Utilisateur</h3>
                <p>Consulter la base documentaire et poser vos questions aux procédures.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Accéder à la recherche", key="btn_select_user"):
            st.session_state.role = "user"
            st.rerun()

    with col2:
        st.markdown(
            """
            <div class="role-card">
                <h3>🛡️ Direction</h3>
                <p>Ajouter des notes, importer des PDF et réindexer la documentation.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Espace Administration", key="btn_select_admin"):
            st.session_state.role = "admin"
            st.rerun()

    st.stop()

# ============================================================
# SÉCURITÉ AUTHENTIFICATION DIRECTION
# ============================================================
if st.session_state.role == "admin" and not st.session_state.admin_unlocked:
    st.markdown("### 🔒 Mot de passe Direction")
    with st.form("form_auth"):
        code = st.text_input("Code d'accès", type="password")
        if st.form_submit_button("Se connecter"):
            if code == os.getenv("ADMIN_CODE", "dg2024"):
                st.session_state.admin_unlocked = True
                st.rerun()
            else:
                st.error("Code incorrect")
    st.stop()

is_admin = (st.session_state.role == "admin" and st.session_state.admin_unlocked)

# ============================================================
# INTERFACE DIRECTION (ADMINISTRATION)
# ============================================================
if is_admin:
    st.title("🛡️ Espace Direction — Gestion Documentaire")

    # 📄 ACTION 1 : AJOUT DE FICHIER PDF COMPLET
    st.markdown('<div class="stCard">', unsafe_allow_html=True)
    st.markdown("### 📄 1. Importer un nouveau document PDF")
    st.caption("Ajoutez une nouvelle procédure sous forme de fichier PDF. Il sera directement sauvegardé et intégré à la mémoire.")

    uploaded_files = st.file_uploader(
        "Choisissez un ou plusieurs fichiers PDF", 
        type=["pdf"], 
        accept_multiple_files=True
    )
    
    if uploaded_files:
        if st.button("⚡ Enregistrer et Indexer le(s) PDF", key="btn_upload_pdf"):
            pdf_folder = os.path.join("..", "my_procedures")
            os.makedirs(pdf_folder, exist_ok=True)
            
            for file in uploaded_files:
                file_path = os.path.join(pdf_folder, file.name)
                with open(file_path, "wb") as f:
                    f.write(file.getbuffer())
            
            with st.spinner("Indexation des nouveaux fichiers en cours..."):
                update_index(pdf_folder, model_embed, INDEX_DIR)
                st.cache_resource.clear()
                st.cache_data.clear()
                st.success(f"✅ {len(uploaded_files)} fichier(s) PDF importé(s) et indexé(s) avec succès !")
    st.markdown('</div>', unsafe_allow_html=True)

    # 📝 ACTION 2 : MODIFICATION CIBLÉE (SAISIE DIRECTE)
    st.markdown('<div class="stCard">', unsafe_allow_html=True)
    st.markdown("### 📝 2. Saisir une modification ciblée (Note)")
    st.caption("Injectez une consigne rapide ou un ajustement de règle sans créer de fichier PDF.")

    with st.form("form_note_ciblee"):
        note_title = st.text_input("Objet de la modification", placeholder="ex: Modification plafond Achats")
        note_text = st.text_area("Détail de la consigne", placeholder="ex: Validation DAF requise dès 1 000 €.")
        
        submit_note = st.form_submit_button("⚡ Publier la note immédiate")
        
        if submit_note:
            if note_title and note_text:
                pdf_folder = os.path.join("..", "my_procedures")
                filename, _, _, _ = add_targeted_note(
                    note_title, note_text, pdf_folder, model_embed, INDEX_DIR
                )
                st.cache_resource.clear()
                st.cache_data.clear()
                st.success(f"✅ Modification enregistrée (`{filename}`) et immédiatement active !")
            else:
                st.error("Veuillez remplir l'objet et le détail de la note.")
    st.markdown('</div>', unsafe_allow_html=True)

    # 🚀 ACTION 3 : RECONSTRUCTION GLOBALE
    st.markdown('<div class="stCard">', unsafe_allow_html=True)
    st.markdown("### 🔄 3. Maintenance globale")
    st.caption("Reconstruire l'intégralité du cerveau documentaire à partir du dossier des procédures.")
    
    if st.button("🚀 Réindexer toute la documentation", key="btn_reindex_all"):
        with st.spinner("Réindexation globale en cours..."):
            pdf_folder = os.path.join("..", "my_procedures")
            update_index(pdf_folder, model_embed, INDEX_DIR)
            st.cache_resource.clear()
            st.cache_data.clear()
            st.success("✅ La base documentaire a été entièrement réindexée !")
    st.markdown('</div>', unsafe_allow_html=True)

    st.stop()

# ============================================================
# CONSULTATION & CHAT (UTILISATEUR)
# ============================================================
@st.cache_resource
def load_resources():
    chunks_path = os.path.join(INDEX_DIR, "chunks.json")
    embeddings_path = os.path.join(INDEX_DIR, "embeddings.npy")

    if not (os.path.exists(chunks_path) and os.path.exists(embeddings_path)):
        return None, None, None

    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    embeddings = np.load(embeddings_path)
    return model_embed, chunks, embeddings

model_ref, chunks, embeddings = load_resources()

if chunks is None:
    st.info("💡 La base documentaire est vide. Connectez-vous en mode Direction pour importer vos premiers PDF ou ajouter des notes.")
    st.stop()

question = st.chat_input("Posez votre question sur les procédures...")

if question and question.strip():
    with st.spinner("Recherche dans les documents..."):
        relevant_chunks = search_chunks(question, chunks, embeddings, model_ref, top_k=4)

    if not relevant_chunks:
        st.warning("Aucune information trouvée dans les procédures.")
    else:
        st.subheader("💡 Réponse")
        response_text = st.write_stream(
            generate_ai_response_stream(question, relevant_chunks, st.session_state.history)
        )

        st.session_state.history.append({"role": "user", "content": question})
        st.session_state.history.append({"role": "assistant", "content": response_text})

        with st.expander("📚 Sources consultées"):
            for item in relevant_chunks:
                chunk = item["chunk"]
                st.markdown(f"**{chunk.get('source_file', 'Document')}**")
                st.info(chunk["text"].strip())