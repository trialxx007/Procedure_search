import base64
import json
import os
import re
import numpy as np
import streamlit as st
from datetime import datetime
from sentence_transformers import SentenceTransformer

from ai import generate_ai_response_stream
from config import EMBEDDING_MODEL_NAME, INDEX_DIR
from indexing import add_targeted_note, remove_source_from_index, search_chunks, update_index
from note_validator import validate_note


def sanitize_filename(name: str) -> str:
    """Supprime les caractères dangereux d'un nom de fichier."""
    name = re.sub(r'[<>:"/\\|?*]', '', name)
    name = re.sub(r'\.{2,}', '.', name)
    name = name.strip('. ')
    return name or "unnamed"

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

/* Forcer la barre de saisie en bas de l'écran,
   TOUJOURS visible pendant le scroll des réponses */
[data-testid="stBottomBlockContainer"] {
    position: fixed !important;
    bottom: 0 !important;
    left: 0 !important;
    right: 0 !important;
    z-index: 9999 !important;
    padding: 0.75rem 1rem 1rem 1rem !important;
}
[data-testid="stBottomBlockContainer"] > div {
    max-width: 100% !important;
}
/* Ajouter une marge basse au contenu pour ne pas être masqué par la barre */
[data-testid="stMainBlockContainer"],
.stMainBlockContainer {
    padding-bottom: 6rem !important;
}

/* ===== STYLE DES RÉPONSES ===== */
/* Headers dans les réponses markdown */
[data-testid="stChatMessage"] h3 {
    font-size: 1.1rem !important;
    font-weight: 700 !important;
    margin-top: 1.2rem !important;
    margin-bottom: 0.5rem !important;
    padding-bottom: 0.3rem !important;
    border-bottom: 2px solid #334155 !important;
}
[data-testid="stChatMessage"] h3:first-child {
    margin-top: 0 !important;
    padding-top: 0 !important;
}

/* Callouts / blockquotes (points de vigilance) */
[data-testid="stChatMessage"] blockquote {
    background: rgba(30, 41, 59, 0.7) !important;
    border-left: 4px solid #f59e0b !important;
    border-radius: 0 8px 8px 0 !important;
    padding: 0.8rem 1rem !important;
    margin: 0.8rem 0 !important;
    color: #fbbf24 !important;
    font-style: normal !important;
    font-size: 0.92rem !important;
}

/* Listes dans les réponses */
[data-testid="stChatMessage"] ul,
[data-testid="stChatMessage"] ol {
    padding-left: 1.2rem !important;
    line-height: 1.7 !important;
}
[data-testid="stChatMessage"] li {
    margin-bottom: 0.3rem !important;
    font-size: 0.95rem !important;
}

/* Texte en gras dans les réponses (acteurs, documents) */
[data-testid="stChatMessage"] strong {
    color: #93c5fd !important;
}

/* Séparateur HR */
[data-testid="stChatMessage"] hr {
    border: none !important;
    border-top: 1px solid #334155 !important;
    margin: 1rem 0 !important;
}

/* Texte italique dans les réponses */
[data-testid="stChatMessage"] em {
    color: #94a3b8 !important;
    font-size: 0.88rem !important;
}

/* Style du chat message assistant */
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
    background: transparent !important;
    padding: 0.5rem 0 !important;
}

/* Style du chat message user */
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    background: transparent !important;
}

/* ===== ANIMATION SPINNER ===== */
.stSpinner > div {
    border-color: #2563eb !important;
    border-top-color: #60a5fa !important;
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
# ONGLETS PRINCIPAUX
# `key` permet de connaître l'onglet actif via st.session_state.
# Quand une question vient d'être posée, on bascule sur l'onglet
# Chat AVANT toute instanciation du widget tabs (obligation
# Streamlit : on ne peut pas modifier la key d'un widget déjà créé).
# ============================================================
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

if st.session_state.pending_question and "main_tabs" in st.session_state:
    st.session_state.main_tabs = 0

if is_admin:
    tab_chat, tab_notes = st.tabs(["💬 Chat", "📝 Notes"], key="main_tabs", on_change="rerun")
else:
    tab_chat = st.tabs(["💬 Chat"], key="main_tabs", on_change="rerun")[0]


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
            safe_name = sanitize_filename(uploaded_pdf.name)
            save_path = os.path.join("..", "my_procedures", safe_name)
            with open(save_path, "wb") as f2:
                f2.write(uploaded_pdf.getbuffer())
            log_action(admin_name, "UPLOAD_PDF", f"Fichier uploadé : {safe_name}", metadata={"filename": safe_name, "size_bytes": uploaded_pdf.size})
            st.success(f"✅ `{safe_name}` enregistré.")

        st.markdown("---")
        st.markdown("#### 🔄 Maintenance")
        if st.button("🚀 Réindexer toute la base"):
            with st.spinner("Réindexation en cours..."):
                try:
                    update_index(
                        pdf_folder=os.path.join("..", "my_procedures"),
                        model=model,
                        index_dir=os.path.join("..", "procedure_index")
                    )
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
# Le modèle d'embeddings est lourd à charger : on le garde
# en cache SANS JAMAIS le vider (cache_resource).
# Les données (index) sont chargées séparément (cache_data) et
# peuvent être rafraîchies après un ajout/suppression de note.
# ============================================================
@st.cache_resource
def load_model():
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


@st.cache_data(show_spinner=False)
def load_index_data():
    with open(os.path.join(INDEX_DIR, "sheets.json"), "r", encoding="utf-8") as f2:
        sheets = json.load(f2)
    with open(os.path.join(INDEX_DIR, "chunks.json"), "r", encoding="utf-8") as f2:
        chunks = json.load(f2)
    embeddings = np.load(os.path.join(INDEX_DIR, "embeddings.npy"))
    return sheets, chunks, embeddings


model = load_model()

if not os.path.exists(os.path.join(INDEX_DIR, "chunks.json")):
    st.error("⚠️ L'index n'existe pas encore !")
    st.stop()

sheets, chunks, embeddings = load_index_data()

# ============================================================
# Indexation rapide : met à jour l'index SI des fichiers
# (notes ajoutées manuellement, PDF récents) sont absents.
# Ne calcule les embeddings que pour les NOUVEAUX fichiers.
# Ne s'exécute QU'UNE SEULE FOIS par session (pas à chaque rerun),
# sinon chaque question déclencherait une revérification.
# ============================================================
if "index_checked" not in st.session_state:
    st.session_state.index_checked = False

if not st.session_state.index_checked:
    import glob as _glob
    _indexed = {s.get("source_file") for s in (sheets or [])}
    _proc_dir = os.path.join("..", "my_procedures")
    _proc_files = set()
    for _ext in ("*.pdf", "*.txt"):
        _proc_files.update(os.path.basename(p) for p in _glob.glob(os.path.join(_proc_dir, _ext)))
    _missing = _proc_files - _indexed
    if _missing:
        try:
            with st.spinner(f"🔄 Indexation de {len(_missing)} document(s) nouveau(x)..."):
                sheets, chunks, embeddings = update_index(
                    pdf_folder=_proc_dir, model=model, index_dir=INDEX_DIR
                )
        except Exception as _e:
            st.warning(f"⚠️ Index partiellement obsolète : {_e}")
            sheets, chunks, embeddings = load_index_data()
    st.session_state.index_checked = True


@st.cache_data(ttl=3600, show_spinner=False)
def cached_search(_model, question, _chunks, _embeddings, top_k=4):
    return search_chunks(question, _chunks, _embeddings, _model, top_k=top_k)


# ============================================================
# INTERFACE UTILISATEUR — RECHERCHE & CHAT
# ============================================================
with tab_chat:
    # Affichage de l'historique (cascade : les échanges s'empilent du haut vers le bas)
    for msg in st.session_state.chat_history:
        role = msg["role"]
        with st.chat_message(role):
            st.markdown(msg["content"])

    # Question à traiter (posée via la barre fixe en bas de page)
    query_params = st.query_params
    terme_clique = query_params.get("term", None)
    if terme_clique:
        question = f"Qu'est-ce que {terme_clique} ?"
        st.query_params.clear()
    else:
        question = st.session_state.pending_question
        st.session_state.pending_question = None

    if question and question.strip():
        user_label = admin_name if is_admin else "user"
        log_action(user_label, "SEARCH", f"Recherche : {question[:120]}", metadata={"full_question": question})

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("🔍 Recherche..."):
                relevant_chunks = cached_search(model, question, chunks, embeddings, top_k=10)

            if not relevant_chunks:
                st.markdown(
                    "📭 **Aucune information trouvée** dans les procédures.\n\n"
                    "Essayez de reformuler votre question ou vérifiez que le document est bien indexé."
                )
                log_action(user_label, "SEARCH_EMPTY", "Aucun résultat trouvé", level="warning", metadata={"question": question})
            else:
                response_container = st.empty()
                full_response = ""

                # Scrolle vers la réponse (une fois au début ; le contenu
                # s'y étend ensuite naturellement)
                st.components.v1.html(
                    "<script>"
                    "window.parent.scrollTo(0, window.parent.document.body.scrollHeight);"
                    "</script>",
                    height=0,
                )

                for token in generate_ai_response_stream(question, relevant_chunks, st.session_state.chat_history):
                    full_response += token
                    response_container.markdown(full_response)

                if not full_response.strip():
                    response_container.markdown(
                        "⚠️ **Le service de génération n'a pas pu produire une réponse.**\n\n"
                        "Réessayez dans quelques instants."
                    )
                    full_response = "⚠️ Réponse vide"

                sources_files = list(set(
                    c.get("chunk", {}).get("source_file", "Document inconnu")
                    for c in relevant_chunks
                ))
                st.markdown("---")
                with st.expander(f"📄 Sources ({len(sources_files)})", expanded=False):
                    for src in sources_files:
                        st.markdown(f"📄 `{src}`")

            st.session_state.chat_history.append({"role": "user", "content": question})
            st.session_state.chat_history.append({"role": "assistant", "content": full_response if full_response else "📭 Aucune information trouvée."})

            log_action(
                user_label, "AI_RESPONSE", "Réponse générée",
                metadata={
                    "question": question,
                    "response_length": len(full_response),
                    "sources": [c.get("chunk", {}).get("source_file", "N/A") for c in relevant_chunks],
                    "chunks_count": len(relevant_chunks)
                }
            )


# ============================================================
# ONGLET NOTES — DIRECTION
# ============================================================
if is_admin:
    with tab_notes:
        st.markdown("### 📝 Ajouter une note ciblée")
        st.caption("Les notes sont indexées et intégrées à la base de recherche.")

        note_title = st.text_input("Titre de la note", key="note_title")
        note_content = st.text_area("Contenu de la note", key="note_content", height=200)

        if st.button("💾 Enregistrer la note", key="btn_save_note"):
            is_valid, error_msg = validate_note(note_title, note_content)
            if is_valid:
                safe_title = sanitize_filename(note_title.replace(chr(32), chr(95)))
                note_id = f"N-{datetime.now().strftime('%Y%m%d%H%M%S')}-{safe_title[:6].upper() or 'NOTE'}"

                with st.spinner("🔄 Indexation rapide de la note en cours..."):
                    try:
                        # Réutilise le modèle déjà en cache (pas de rechargement).
                        filename, _, _, _ = add_targeted_note(
                            note_title=note_title,
                            note_text=note_content,
                            pdf_folder=os.path.join("..", "my_procedures"),
                            model=model,
                            index_dir=os.path.join("..", "procedure_index"),
                            author=admin_name or "Inconnu",
                            note_id=note_id,
                        )
                        # Invalide UNIQUEMENT les données de l'index (pas le modèle).
                        st.cache_data.clear()
                        st.success(f"✅ Note **{note_title}** enregistrée et indexée ! Vous pouvez maintenant la rechercher.")
                    except Exception as e:
                        st.warning(f"⚠️ Enregistrement direct, mais erreur d'indexation : {e}")
                        st.info("Cliquez sur « 🚀 Réindexer toute la base » dans le menu à gauche.")
                log_action(admin_name, "ADD_NOTE", f"Note publiée : {note_title} (ID {note_id})", metadata={"title": note_title, "filename": filename, "note_id": note_id, "author": admin_name})
                st.rerun()
            else:
                st.error(f"❌ {error_msg}")

        st.markdown("---")
        st.markdown("#### 📋 Historique des notes")
        st.caption("Consultez toutes les notes publiées et supprimez celles qui ne sont plus utiles.")

        existing_notes = sorted(
            [f for f in os.listdir(os.path.join("..", "my_procedures")) if f.startswith("NOTE_") and f.endswith(".txt")],
            reverse=True,
        )

        if not existing_notes:
            st.info("Aucune note enregistrée pour le moment.")

        # Regroupement par titre de note (les versions successives d'une même note)
        grouped = {}
        for note_file in existing_notes:
            note_path = os.path.join("..", "my_procedures", note_file)
            try:
                with open(note_path, "r", encoding="utf-8") as f2:
                    content = f2.read()
                title_line = content.split("\n")[0] if content else note_file
                # Normaliser le titre pour le regroupement
                base_title = ""
                for line in content.split("\n"):
                    if line.startswith("TITRE:"):
                        base_title = line.split(":", 1)[-1].strip()
                        break
                if not base_title:
                    base_title = title_line.split(":", 1)[-1].strip() if "TITRE:" in title_line else note_file.replace(".txt", "")
            except Exception:
                base_title = note_file.replace(".txt", "")
            grouped.setdefault(base_title, []).append(note_file)

        def parse_note_meta(note_file):
            """Extrait ID, auteur et date d'une note depuis son contenu."""
            note_path = os.path.join("..", "my_procedures", note_file)
            try:
                with open(note_path, "r", encoding="utf-8") as f2:
                    content = f2.read()
            except Exception:
                return note_file, "Inconnu", "", note_file
            note_id, author, date_str = "", "Inconnu", ""
            for line in content.split("\n"):
                if line.startswith("ID:"):
                    note_id = line.split(":", 1)[-1].strip()
                elif line.startswith("AUTEUR:"):
                    author = line.split(":", 1)[-1].strip() or "Inconnu"
                elif line.startswith("DATE") and not date_str:
                    date_str = line.split(":", 1)[-1].strip().replace("T", " ")[:16]
            return note_id, author, date_str, content

        for base_title, versions in grouped.items():
            st.markdown(f"**📝 {base_title}**")
            for note_file in versions:
                note_id, author, date_str, content = parse_note_meta(note_file)
                note_path = os.path.join("..", "my_procedures", note_file)
                try:
                    label = "  "
                    parts = []
                    if note_id:
                        parts.append(f"ID **`{note_id}`**")
                    if author:
                        parts.append(f"par **👤 {author}**")
                    if date_str:
                        parts.append(f"· {date_str}")
                    header = f"🔍 {' '.join(parts)}" if parts else "🔍 Voir la note"

                    col_view, col_del = st.columns([5, 1])
                    with col_view:
                        with st.expander(header):
                            st.text(content)
                    with col_del:
                        if st.button("🗑️", key=f"del_{note_file}", help=f"Supprimer {note_file}"):
                            try:
                                os.remove(note_path)
                                # Retrait incrémental de la note de l'index (rapide, sans ré-indexer)
                                try:
                                    remove_source_from_index(
                                        note_file,
                                        index_dir=os.path.join("..", "procedure_index"),
                                    )
                                    # Invalide uniquement les données (le modèle reste en cache)
                                    st.cache_data.clear()
                                except Exception as _ie:
                                    pass  # l'index sera réconcilié à la prochaine réindexation
                                log_action(admin_name, "DELETE_NOTE", f"Note supprimée : {note_file}", metadata={"filename": note_file, "note_id": note_id, "author": author})
                                st.success(f"🗑️ Note supprimée : **{note_file}**")
                                st.rerun()
                            except Exception as e:
                                st.error(f"❌ Erreur suppression : {e}")
                except Exception:
                    st.caption(f"⚠️ Impossible de lire {note_file}")
            st.divider()


# ============================================================
# BARRE DE SAISIE — PLACÉE À LA RACINE DE LA PAGE
# Streamlit la fixe automatiquement en bas de l'écran (stBottom),
# toujours visible même en scrollant les réponses (comme Claude).
# Disponible sur TOUS les onglets (Chat et Notes) : la recherche
# est globale et les réponses s'affichent dans l'onglet Chat.
# ============================================================
_typed = st.chat_input("Posez votre question sur les procédures...")
if _typed:
    # Le rerun se charge de tout : pending_question déclenche la réponse,
    # et on bascule l'onglet Chat depuis le début du script (voir plus haut).
    st.session_state.pending_question = _typed
    st.rerun()
