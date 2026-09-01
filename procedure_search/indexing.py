import glob
import json
import os
import re
from datetime import datetime
import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
import hashlib

from chunking import (
    group_sentences_into_chunks,
    guess_title,
    split_into_sentences_with_pages,
    split_into_sheets,
)
from ocr import clean_ocr_text, extract_text_ocr


# ---------------------------------------------------------
# RERANKER (chargé paresseusement pour accélérer le démarrage)
# ---------------------------------------------------------
_reranker_model = None


def _get_reranker():
    global _reranker_model
    if _reranker_model is None:
        _reranker_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _reranker_model


# ---------------------------------------------------------
# CACHE DES STRUCTURES DE RECHERCHE (FAISS + BM25)
# Reconstruire ces index à chaque requête est coûteux.
# On les cache et on ne les reconstruit que si les données
# ont changé (détection via empreinte des embeddings/chunks).
# ---------------------------------------------------------
_cache_key = None
_faiss_index = None
_bm25 = None
_cache_chunks_ref = None
_cache_chunks_len = 0


def _build_search_structures(indexed_chunks, embeddings):
    """Construit (et met en cache) l'index FAISS et BM25."""
    global _cache_key, _faiss_index, _bm25, _cache_chunks_ref, _cache_chunks_len

    if not indexed_chunks:
        return None, None

    # Détection de changement rapide : même objet liste + même longueur
    # => le contenu n'a pas changé, on réutilise les structures en cache.
    # (La liste `indexed_chunks` est réassignée qu'après une réindexation.)
    if (
        _cache_key is not None
        and _cache_chunks_ref is indexed_chunks
        and len(indexed_chunks) == _cache_chunks_len
    ):
        return _faiss_index, _bm25

    # Sinon (contenu changé) : reconstruire
    bm25 = BM25Okapi([
        re.sub(r"[^\w\s]", " ", chunk["text"]).split()
        for chunk in indexed_chunks
    ])

    index = None
    if embeddings is not None and len(embeddings) > 0:
        corpus_embeddings = embeddings.astype("float32").copy()
        faiss.normalize_L2(corpus_embeddings)
        dimension = corpus_embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)
        index.add(corpus_embeddings)

    _cache_key = hashlib.sha256(
        "|".join(c["text"] for c in indexed_chunks).encode("utf-8")
    ).hexdigest()
    _faiss_index = index
    _bm25 = bm25
    _cache_chunks_ref = indexed_chunks
    _cache_chunks_len = len(indexed_chunks)
    return _faiss_index, _bm25


def process_pdf(pdf_path):
    full_text = extract_text_ocr(pdf_path)
    full_text = clean_ocr_text(full_text)
    raw_sheets = split_into_sheets(full_text)

    results = []
    for sheet in raw_sheets:
        title = guess_title(sheet["text"])
        sentences = split_into_sentences_with_pages(
            sheet["text"], sheet["start_page"]
        )
        chunks = group_sentences_into_chunks(sentences)
        results.append({
            "title": title,
            "full_text": sheet["text"],
            "chunks": chunks,
        })
    return results


def build_chunk_index(sheets, model):
    indexed_chunks = []
    for sheet_index, sheet in enumerate(sheets):
        for chunk in sheet["chunks"]:
            indexed_chunks.append({
                "text": chunk["text"],
                "pages": chunk["pages"],
                "sheet_index": sheet_index,
                "sheet_title": sheet["title"],
                "source_file": sheet.get("source_file"),
            })

    texts = [c["text"] for c in indexed_chunks]

    if texts:
        embeddings = model.encode(texts, batch_size=32)
    else:
        if hasattr(model, "get_embedding_dimension"):
            embedding_dim = model.get_embedding_dimension()
        else:
            embedding_dim = model.get_sentence_embedding_dimension()
        embeddings = np.empty((0, embedding_dim))

    return indexed_chunks, embeddings


def save_index(sheets, indexed_chunks, embeddings, index_dir):
    os.makedirs(index_dir, exist_ok=True)
    # Écriture JSON compacte (sans indent) pour un écriture rapide
    with open(
        os.path.join(index_dir, "sheets.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(sheets, f, ensure_ascii=False, separators=(",", ":"))
    with open(
        os.path.join(index_dir, "chunks.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(indexed_chunks, f, ensure_ascii=False, separators=(",", ":"))
    np.save(os.path.join(index_dir, "embeddings.npy"), embeddings)


def load_index(index_dir):
    sheets_path = os.path.join(index_dir, "sheets.json")
    chunks_path = os.path.join(index_dir, "chunks.json")
    embeddings_path = os.path.join(index_dir, "embeddings.npy")

    if all(
        os.path.exists(p) for p in [sheets_path, chunks_path, embeddings_path]
    ):
        with open(sheets_path, "r", encoding="utf-8") as f:
            sheets = json.load(f)
        with open(chunks_path, "r", encoding="utf-8") as f:
            indexed_chunks = json.load(f)
        embeddings = np.load(embeddings_path)
        return sheets, indexed_chunks, embeddings
    return [], [], None


# ---------------------------------------------------------
# NOUTIL : AJOUT D'UNE MODIFICATION CIBLÉE (NOTE / PATCH)
# Injecte instantanément le chunk + embedding dans l'index
# SANS ré-indexer tout le corpus (rapide, adapté aux petites notes).
# ---------------------------------------------------------
def add_targeted_note(
    note_title, note_text, pdf_folder, model, index_dir,
    author="Inconnu", note_id="",
):
    """
    Crée une note ciblée (format ID/TITRE/AUTEUR/DATE), la sauvegarde dans
    my_procedures et l'injecte instantanément dans l'index FAISS/BM25
    sans tout ré-indexer (seul le nouvel embedding est calculé).
    """
    existing_sheets, existing_chunks, existing_embeddings = load_index(index_dir)

    # 1. Génération de l'ID si non fourni
    if not note_id:
        clean_seed = re.sub(r"[^\w]", "", note_title)[:6].upper() or "NOTE"
        note_id = f"N-{datetime.now().strftime('%Y%m%d%H%M%S')}-{clean_seed}"

    # 2. Sauvegarde du fichier texte sur le disque
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    clean_title = re.sub(r"[^\w\s-]", "", note_title).strip().replace(" ", "_")
    filename = f"NOTE_{clean_title}_{timestamp}.txt"
    file_path = os.path.join(pdf_folder, filename)

    formatted_content = (
        f"ID: {note_id}\n"
        f"TITRE: {note_title}\n"
        f"AUTEUR: {author}\n"
        f"DATE: {datetime.now().isoformat()}\n\n"
        f"{note_text}"
    )
    os.makedirs(pdf_folder, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(formatted_content)

    # 3. Création de la Sheet et du Chunk pour cette note
    new_sheet = {
        "title": f"Note: {note_title}",
        "full_text": formatted_content,
        "source_file": filename,
        "chunks": [{"text": formatted_content, "pages": [1]}]
    }

    sheet_index = len(existing_sheets)
    new_chunk = {
        "text": formatted_content,
        "pages": [1],
        "sheet_index": sheet_index,
        "sheet_title": f"Note: {note_title}",
        "source_file": filename
    }

    # 4. Calcul de l'embedding pour cette note uniquement (pas tout le corpus)
    new_embedding = model.encode([formatted_content], convert_to_numpy=True)

    # 5. Fusion incrémentale avec l'index existant
    total_sheets = existing_sheets + [new_sheet]
    total_chunks = existing_chunks + [new_chunk]

    if existing_embeddings is not None and len(existing_embeddings) > 0:
        total_embeddings = np.vstack([existing_embeddings, new_embedding])
    else:
        total_embeddings = new_embedding

    save_index(total_sheets, total_chunks, total_embeddings, index_dir)

    # 6. Invalidation du cache FAISS/BM25 (la liste de chunks a changé)
    global _cache_key
    _cache_key = None
    return filename, total_sheets, total_chunks, total_embeddings


def remove_source_from_index(source_file, index_dir):
    """
    Retire toutes les sheets/chunks associés à un fichier source (note supprimée)
    de l'index, de façon incrémentale, sans ré-indexer tout le corpus.
    Retourne (sheets, chunks, embeddings) mis à jour.
    """
    sheets, chunks, embeddings = load_index(index_dir)
    if not sheets:
        return sheets, chunks, embeddings

    # Garder les sheets qui ne correspondent pas au fichier supprimé,
    # en mémorisant leur position d'origine pour réassigner les sheet_index.
    keep_positions = []  # (nouvel_index, ancien_index) pour les sheets conservées
    new_sheets = []
    for old_idx, s in enumerate(sheets):
        if s.get("source_file") != source_file:
            new_sheets.append(s)
            keep_positions.append((len(new_sheets) - 1, old_idx))

    # Map ancien sheet_index -> nouveau sheet_index
    old_to_new = {old: new for new, old in keep_positions}

    new_chunks = []
    keep_emb_mask = []
    for c in chunks:
        old_sheet_index = c.get("sheet_index", -1)
        if old_sheet_index in old_to_new:
            cc = dict(c)
            cc["sheet_index"] = old_to_new[old_sheet_index]
            new_chunks.append(cc)
            keep_emb_mask.append(True)
        else:
            keep_emb_mask.append(False)

    if embeddings is not None and len(embeddings) == len(keep_emb_mask):
        embeddings = embeddings[np.array(keep_emb_mask, dtype=bool)]

    save_index(new_sheets, new_chunks, embeddings, index_dir)

    global _cache_key
    _cache_key = None
    return new_sheets, new_chunks, embeddings


def update_index(pdf_folder, model, index_dir):
    """Réindexation globale (fichiers PDF et notes TXT)."""
    existing_sheets, existing_chunks, existing_embeddings = load_index(index_dir)
    already_indexed_files = {s.get("source_file") for s in existing_sheets}

    # Inclus les PDF et les notes TXT
    pdf_paths = glob.glob(os.path.join(pdf_folder, "*.pdf"))
    txt_paths = glob.glob(os.path.join(pdf_folder, "*.txt"))
    all_paths = pdf_paths + txt_paths

    new_files = [
        p for p in all_paths if os.path.basename(p) not in already_indexed_files
    ]

    if not new_files:
        return existing_sheets, existing_chunks, existing_embeddings

    new_sheets = []
    for path in new_files:
        file_name = os.path.basename(path)
        if path.endswith(".pdf"):
            sheets = process_pdf(path)
        else:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            sheets = [{
                "title": f"Note: {file_name}",
                "full_text": content,
                "chunks": [{"text": content, "pages": [1]}]
            }]
            
        for s in sheets:
            s["source_file"] = file_name
        new_sheets.extend(sheets)

    total_sheets = existing_sheets + new_sheets
    new_indexed_chunks, new_embeddings = build_chunk_index(new_sheets, model)

    offset = len(existing_sheets)
    for c in new_indexed_chunks:
        c["sheet_index"] += offset

    if len(new_embeddings) > 0:
        if existing_embeddings is not None and len(existing_embeddings) > 0:
            total_indexed_chunks = existing_chunks + new_indexed_chunks
            total_embeddings = np.vstack([existing_embeddings, new_embeddings])
        else:
            total_indexed_chunks = new_indexed_chunks
            total_embeddings = new_embeddings
    else:
        total_indexed_chunks = existing_chunks
        total_embeddings = existing_embeddings

    save_index(total_sheets, total_indexed_chunks, total_embeddings, index_dir)
    return total_sheets, total_indexed_chunks, total_embeddings


# ---------------------------------------------------------
# MOTEURS DE RECHERCHE HYBRIDE & RE-RANKING
# ---------------------------------------------------------

def search_faiss(question, indexed_chunks, embeddings, model, top_n=8):
    if len(embeddings) == 0:
        return []

    index, _ = _build_search_structures(indexed_chunks, embeddings)
    if index is None:
        return []

    question_embedding = model.encode([question]).astype("float32")
    faiss.normalize_L2(question_embedding)

    scores, indices = index.search(question_embedding, top_n)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx != -1 and idx < len(indexed_chunks):
            results.append((idx, float(score)))
    return results


def search_bm25(question, indexed_chunks, top_n=8):
    if not indexed_chunks:
        return []

    _, bm25 = _build_search_structures(indexed_chunks, None)
    if bm25 is None:
        return []

    tokenized_query = re.sub(r"[^\w\s]", " ", question).split()
    scores = bm25.get_scores(tokenized_query)

    top_indices = np.argsort(scores)[-top_n:][::-1]

    results = []
    for idx in top_indices:
        if scores[idx] > 0:
            results.append((int(idx), float(scores[idx])))
    return results


def search_hybrid_rerank(
    question, indexed_chunks, embeddings, model, top_k=4
):
    if len(indexed_chunks) == 0 or embeddings is None or len(embeddings) == 0:
        return []

    faiss_candidates = search_faiss(
        question, indexed_chunks, embeddings, model, top_n=8
    )
    bm25_candidates = search_bm25(question, indexed_chunks, top_n=8)

    candidate_indices = list(
        set(
            [idx for idx, _ in faiss_candidates]
            + [idx for idx, _ in bm25_candidates]
        )
    )

    if not candidate_indices:
        return []

    candidate_chunks = [indexed_chunks[idx] for idx in candidate_indices]

    pairs = [[question, chunk["text"]] for chunk in candidate_chunks]
    rerank_scores = _get_reranker().predict(pairs)

    results = []
    for i, score in enumerate(rerank_scores):
        results.append({"chunk": candidate_chunks[i], "score": float(score)})

    reranked_results = sorted(results, key=lambda x: x["score"], reverse=True)
    return reranked_results[:top_k]


def search(question, indexed_chunks, embeddings, model, top_n=4):
    return search_hybrid_rerank(
        question, indexed_chunks, embeddings, model, top_k=top_n
    )


def search_chunks(question, indexed_chunks, embeddings, model, top_k=4):
    return search(question, indexed_chunks, embeddings, model, top_n=top_k)