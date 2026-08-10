import base64
import json
import os
import numpy as np
import streamlit as st
from datetime import datetime
from sentence_transformers import SentenceTransformer

from ai import generate_ai_response_stream
from config import EMBEDDING_MODEL_NAME, INDEX_DIR
from indexing import search_chunks

st.set_page_config(
    page_title="Recherche de Procédures",
    page_icon="assets/logodef.png",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ============================================================
# CSS + HERO
# ============================================================
def get_base64_image(image_path):
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode('utf-8')


logo_base64 = get_base64_image("assets/logodef.png") if os.path.exists("assets/logodef.png") else ""

css_block = '''
<style>
/* Fond global */
.stApp {
    background: #0f172a !important;
}

/* Cacher header/footer */
header, footer, [data-testid='stHeader'] {
    display: none !important;
}

/* ===== BARRE DE CHAT ===== */
[data-testid='stBottom'] {
    background: transparent !important;
    background-color: transparent !important;
}
[data-testid='stBottom'] > div {
    background: transparent !important;
    background-color: transparent !important;
}
[data-testid='stBottomBlockContainer'] {
    background: transparent !important;
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
}
[data-testid='stBottomBlockContainer'] > div {
    background: transparent !important;
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
}
[data-testid='stChatInputContainer'] {
    background: transparent !important;
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
}
[data-testid='stChatInputContainer'] > div {
    background: transparent !important;
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
}
[data-testid='stChatInput'] {
    background-color: #1e293b !important;
    border: 1px solid #334155 !important;
    border-radius: 14px !important;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4) !important;
}
[data-testid='stChatInput'] textarea {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    caret-color: #60a5fa !important;
}
[data-testid='stChatInput'] button {
    background-color: #2563eb !important;
    color: #ffffff !important;
    border-radius: 8px !important;
}

/* Bouton Accueil fixé en haut à gauche */
.st-key-btn_home_top {
    position: fixed !important;
    top: 16px !important;
    left: 20px !important;
    z-index: 999999 !important;
    width: auto !important;
}
.st-key-btn_home_top > button {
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
}
.st-key-btn_home_top > button:hover {
    background-color: #334155 !important;
    color: #ffffff !important;
    border-color: #60a5fa !important;
}
</style>
<div style="text-align:center; margin:2rem 0;">
    <img src="data:image/png;base64,LOGO_PLACEHOLDER" style="width:68px; border-radius:16px;">
    <h1 style="color:#fff; font-size:36px; margin-top:0.5rem;">Assistant Procédures</h1>
</div>
'''

css_block = css_block.replace('LOGO_PLACEHOLDER', logo_base64)
st.markdown(css_block, unsafe_allow_html=True)


# ============================================================
# LOGS AMÉLIORÉS
# ============================================================
LOG_FILE = "../logs/admin_logs.json"
os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)


def log_action(user_name: str, action_type: str, details: str, level: str = 'info', metadata: dict = None):
    '''Enregistre une action nominative avec timestamp et métadonnées.'''
    try:
        entry = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "user": user_name or "anonymous",
            "action": action_type,
            "details": details,
            "level": level,
            "metadata": metadata or {}
        }
        logs = []
        if os.path.exists(LOG_FILE):
            with open(LOG_FILE, "r", encoding="utf-8") as f2:
                try:
                    logs = json.load(f2)
                except json.JSONDecodeError:
                    logs = []
        logs.append(entry)
        if len(logs) > 5000:
            logs = logs[-5000:]
        with open(LOG_FILE, "w", encoding="utf-8") as f2:
            json.dump(logs, f2, ensure_ascii=False, indent=2)
    except Exception:
        pass


def get_logs(action_filter: str = None, user_filter: str = None, limit: int = 100):
    '''Récupère les logs avec filtres optionnels.'''
    try:
        if not os.path.exists(LOG_FILE):
            return []
        with open(LOG_FILE, "r", encoding="utf-8") as f2:
            logs = json.load(f2)
        logs = list(reversed(logs))
        if action_filter:
            logs = [l for l in logs if l.get("action") == action_filter]
        if user_filter:
            logs = [l for l in logs if user_filter.lower() in l.get("user", "").lower()]
        return logs[:limit]
    except Exception:
        return []


def get_log_stats():
    '''Retourne quelques statistiques rapides.'''
    try:
        logs = get_logs(limit=5000)
        today = datetime.now().strftime("%Y-%m-%d")
        today_count = len([l for l in logs if l.get("timestamp", "").startswith(today)])
        actions = {}
        for l in logs:
            a = l.get("action", "UNKNOWN")
            actions[a] = actions.get(a, 0) + 1
        return {"total": len(logs), "today": today_count, "actions": actions}
    except Exception:
        return {"total": 0, "today": 0, "actions": {}}


# ============================================================
# SESSION STATE
# ============================================================
if "role" not in st.session_state:
    st.session_state.role = None
if "admin_unlocked" not in st.session_state:
    st.session_state.admin_unlocked = False
if "admin_name" not in st.session_state:
    st.session_state.admin_name = ""
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# ============================================================
# LANDING PAGE — SÉLECTION DU RÔLE
# ============================================================
if st.session_state.role is None:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### 👤 Utilisateur")
        st.markdown("Consulter les procédures.")
        if st.button("Accéder", key="btn_user", use_container_width=True):
            st.session_state.role = "user"
            log_action("anonymous", "ROLE_SELECT", "Sélection du rôle Utilisateur")
            st.rerun()
    with c2:
        st.markdown("### 🛡️ Direction")
        st.markdown("Ajouter des procédures et gérer la base.")
        if st.button("Accéder", key="btn_admin", use_container_width=True):
            st.session_state.role = "admin"
            log_action("anonymous", "ROLE_SELECT", "Sélection du rôle Direction")
            st.rerun()
    st.stop()


# ============================================================
# AUTHENTIFICATION DIRECTION (NOM + CODE)
# ============================================================
if st.session_state.role == "admin" and not st.session_state.admin_unlocked:
    st.markdown("## 🔒 Accès Direction")
    name = st.text_input("Votre nom / prénom", key="admin_name_input")
    code = st.text_input("Code d'accès", type='password', key='admin_code_input')
    c1, c2 = st.columns([1, 3])
    with c1:
        if st.button("Valider"):
            if name.strip() and code == os.getenv("ADMIN_CODE", "dg2024"):
                st.session_state.admin_unlocked = True
                st.session_state.admin_name = name.strip()
                log_action(name.strip(), "AUTH_SUCCESS", "Connexion admin réussie", level="security")
                st.rerun()
            elif not name.strip():
                st.error("Veuillez entrer votre nom")
                log_action("unknown", "AUTH_FAILURE", "Tentative sans nom", level="warning")
            else:
                st.error("Code incorrect")
                log_action(name.strip() if name.strip() else 'unknown', "AUTH_FAILURE", "Code d'accès incorrect", level='security')
    with c2:
        if st.button("← Retour"):
            st.session_state.role = None
            st.rerun()
    st.stop()


is_admin = (st.session_state.role == 'admin')
admin_name = st.session_state.admin_name


# ============================================================
# BOUTON RETOUR ACCUEIL
# ============================================================
if st.session_state.role is not None:
    if st.button("🏠 Accueil", key="btn_home_top"):
        st.session_state.role = None
        st.session_state.admin_unlocked = False
        st.session_state.admin_name = ""
        st.rerun()


# ============================================================
# SIDEBAR — ADMIN & UTILISATEUR
# ============================================================
with st.sidebar:
    if is_admin:
        st.success(f"🛡️ Connecté : **{admin_name}**")
        if st.button("🚪 Déconnexion"):
            log_action(admin_name, "LOGOUT", "Déconnexion admin")
            st.session_state.role = None
            st.session_state.admin_unlocked = False
            st.session_state.admin_name = ""
            st.rerun()

        st.markdown("---")
        st.markdown("#### 📄 Ajouter un document PDF")
        uploaded_pdf = st.file_uploader("Choisir un fichier", type="pdf", label_visibility="collapsed")
        if uploaded_pdf is not None:
            save_path = os.path.join("..", "my_procedures", uploaded_pdf.name)
            with open(save_path, "wb") as f2:
                f2.write(uploaded_pdf.getbuffer())
            log_action(admin_name, "UPLOAD_PDF", f"Fichier uploadé : {uploaded_pdf.name}", metadata={"filename": uploaded_pdf.name, "size_bytes": uploaded_pdf.size})
            st.success(f"✅ `{uploaded_pdf.name}` enregistré.")

        st.markdown("---")
        st.markdown("#### 📝 Ajouter une note ciblée")
        note_title = st.text_input("Titre de la note", key="note_title")
        note_content = st.text_area("Contenu de la note", key="note_content")
        if st.button("💾 Enregistrer la note"):
            if note_title and note_content:
                note_filename = f"NOTE_{note_title.replace(chr(32), chr(95))}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
                note_path = os.path.join("..", "my_procedures", note_filename)
                with open(note_path, "w", encoding="utf-8") as f2:
                    f2.write(f"TITRE: {note_title}\nDATE: {datetime.now().isoformat()}\n\n{note_content}")
                log_action(admin_name, "ADD_NOTE", f"Note publiée : {note_title}", metadata={"title": note_title, "filename": note_filename})
                st.success("✅ Note enregistrée")
            else:
                st.warning("Remplissez le titre et le contenu.")

        st.markdown("---")
        st.markdown("#### 🔄 Maintenance")
        if st.button("🚀 Réindexer toute la base"):
            with st.spinner("Réindexation en cours..."):
                try:
                    import sys
                    sys.path.insert(0, "..")
                    from procedure_search.indexing import update_index
                    from sentence_transformers import SentenceTransformer
                    model_reindex = SentenceTransformer(EMBEDDING_MODEL_NAME)
                    update_index(
                        pdf_folder=os.path.join("..", "my_procedures"),
                        model=model_reindex,
                        index_dir=os.path.join("..", "procedure_index")
                    )
                    st.cache_resource.clear()
                    st.cache_data.clear()
                    log_action(admin_name, "REINDEX", "Réindexation globale effectuée")
                    st.success("✅ Base réindexée ! F5 pour rafraîchir.")
                except Exception as e:
                    log_action(admin_name, "REINDEX_ERROR", str(e), level="error")
                    st.error(f"❌ Erreur : {e}")

        # --- Journal d'activité ---
        st.markdown("---")
        st.markdown("#### 📋 Journal d'activité")

        stats = get_log_stats()
        st.caption(f"**{stats['today']}** action(s) aujourd'hui — **{stats['total']}** au total")

        with st.expander("🔍 Filtrer les logs"):
            f_action = st.selectbox("Action", ["Toutes", "UPLOAD_PDF", "ADD_NOTE", "REINDEX", "AUTH_SUCCESS", "AUTH_FAILURE", "SEARCH", "AI_RESPONSE", "ROLE_SELECT", "LOGOUT"], key="filter_action")
            f_user = st.text_input("Utilisateur", placeholder="Nom...", key="filter_user")
            f_limit = st.slider("Nombre d'entrées", 10, 200, 30, key='filter_limit')

        logs_display = get_logs(
            action_filter=f_action if f_action != "Toutes" else None,
            user_filter=f_user if f_user else None,
            limit=f_limit
        )

        if logs_display:
            for log in logs_display:
                level_emoji = {"info": "🔵", "warning": "🟡", "error": "🔴", "security": "🟣"}.get(log.get("level", "info"), "⚪")
                ts = log.get("timestamp", "")
                user = log.get("user", "")
                action = log.get("action", "")
                details = log.get("details", "")
                st.markdown(f"`{ts}` {level_emoji} **{user}** — `{action}`  \n<span style='color:#94a3b8;font-size:0.8rem'>{details}</span>", unsafe_allow_html=True)
                if log.get("metadata"):
                    with st.popover('ℹ️', use_container_width=False):
                        st.json(log["metadata"])
                st.divider()
        else:
            st.info("Aucun log trouvé.")

        # Export
        if st.button("📥 Exporter les logs (JSON)"):
            export_name = f"logs_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            export_path = os.path.join("..", "logs", export_name)
            try:
                all_logs = get_logs(limit=5000)
                with open(export_path, "w", encoding="utf-8") as f2:
                    json.dump(all_logs, f2, ensure_ascii=False, indent=2)
                with open(export_path, "rb") as f2:
                    st.download_button("Télécharger", f2, file_name=export_name, mime="application/json")
            except Exception as e:
                st.error(f"Erreur export : {e}")

    else:
        st.info("👤 Mode Utilisateur")
        if st.button("Changer de rôle"):
            st.session_state.role = None
            st.rerun()


# ============================================================
# CHARGEMENT DES RESSOURCES
# ============================================================
@st.cache_resource
def load_resources():
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    sheets_path = os.path.join(INDEX_DIR, "sheets.json")
    chunks_path = os.path.join(INDEX_DIR, "chunks.json")
    embeddings_path = os.path.join(INDEX_DIR, "embeddings.npy")

    if not (os.path.exists(sheets_path) and os.path.exists(chunks_path) and os.path.exists(embeddings_path)):
        return None, None, None, None

    with open(sheets_path, "r", encoding="utf-8") as f2:
        sheets = json.load(f2)
    with open(chunks_path, "r", encoding="utf-8") as f2:
        chunks = json.load(f2)
    embeddings = np.load(embeddings_path)
    return model, sheets, chunks, embeddings


model, sheets, chunks, embeddings = load_resources()

if chunks is None:
    st.error("⚠️ L'index n'existe pas encore !")
    st.stop()


@st.cache_data(ttl=3600, show_spinner=False)
def cached_search(_model, question, _chunks, _embeddings, top_k=4):
    return search_chunks(question, _chunks, _embeddings, _model, top_k=top_k)


# ============================================================
# INTERFACE UTILISATEUR — RECHERCHE & CHAT
# ============================================================
query_params = st.query_params
terme_clique = query_params.get("term", None)

if terme_clique:
    question = f"Qu'est-ce que {terme_clique} ?"
    st.query_params.clear()
else:
    question = st.chat_input("Posez votre question sur les procédures...")

if question and question.strip():
    user_label = admin_name if is_admin else "user"
    log_action(user_label, "SEARCH", f"Recherche : {question[:120]}", metadata={"full_question": question})

    with st.spinner("Recherche dans les documents..."):
        relevant_chunks = cached_search(model, question, chunks, embeddings, top_k=4)

    if not relevant_chunks:
        st.warning("Aucune information trouvée dans les procédures.")
        log_action(user_label, "SEARCH_EMPTY", "Aucun résultat trouvé", level="warning", metadata={"question": question})
    else:
        st.subheader("💡 Réponse")
        response_container = st.empty()
        full_response = ""

        for token in generate_ai_response_stream(question, relevant_chunks, st.session_state.chat_history):
            full_response += token
            response_container.markdown(full_response)

        st.session_state.chat_history.append({"role": "user", "content": question})
        st.session_state.chat_history.append({"role": "assistant", "content": full_response})

        log_action(
            user_label, "AI_RESPONSE", "Réponse générée",
            metadata={
                "question": question,
                "response_length": len(full_response),
                "sources": [c.get("chunk", {}).get("source_file", "N/A") for c in relevant_chunks],
                "chunks_count": len(relevant_chunks)
            }
        )

        with st.expander("📚 Sources consultées"):
            for item in relevant_chunks:
                chunk = item.get("chunk", {})
                source = chunk.get("source_file", "Document inconnu")
                text = chunk.get("text", "").strip()
                st.markdown(f"**{source}**")
                st.info(text[:500] + ("..." if len(text) > 500 else ""))
