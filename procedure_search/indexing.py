import glob
import json
import os
import re
from datetime import datetime
import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from chunking import (
    group_sentences_into_chunks,
    guess_title,
    split_into_sentences_with_pages,
    split_into_sheets,
)
from ocr import clean_ocr_text, extract_text_ocr

# Modèle de Reranking
reranker_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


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
        embedding_dim = model.get_sentence_embedding_dimension()
        embeddings = np.empty((0, embedding_dim))

    return indexed_chunks, embeddings


def save_index(sheets, indexed_chunks, embeddings, index_dir):
    os.makedirs(index_dir, exist_ok=True)
    with open(
        os.path.join(index_dir, "sheets.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(sheets, f, ensure_ascii=False, indent=2)
    with open(
        os.path.join(index_dir, "chunks.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(indexed_chunks, f, ensure_ascii=False, indent=2)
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
# ---------------------------------------------------------
def add_targeted_note(note_title, note_text, pdf_folder, model, index_dir):
    """
    Crée une note de modification ciblée, la sauvegarde dans les procédures
    et l'injecte instantanément dans l'index FAISS/BM25 sans tout ré-indexer.
    """
    existing_sheets, existing_chunks, existing_embeddings = load_index(index_dir)

    # 1. Sauvegarde du fichier texte sur le disque
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    clean_title = re.sub(r"[^\w\s-]", "", note_title).strip().replace(" ", "_")
    filename = f"NOTE_{timestamp}_{clean_title}.txt"
    file_path = os.path.join(pdf_folder, filename)

    formatted_content = f"NOTE DE MISE À JOUR : {note_title}\nDATE : {datetime.now().strftime('%d/%m/%Y')}\n\nCONSIGNE / MODIFICATION :\n{note_text}"
    os.makedirs(pdf_folder, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(formatted_content)

    # 2. Création de la Sheet et du Chunk pour cette note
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

    # 3. Calcul de l'embedding pour cette note uniquement
    new_embedding = model.encode([formatted_content], convert_to_numpy=True)

    # 4. Fusion avec l'index existant
    total_sheets = existing_sheets + [new_sheet]
    total_chunks = existing_chunks + [new_chunk]

    if existing_embeddings is not None and len(existing_embeddings) > 0:
        total_embeddings = np.vstack([existing_embeddings, new_embedding])
    else:
        total_embeddings = new_embedding

    save_index(total_sheets, total_chunks, total_embeddings, index_dir)
    return filename, total_sheets, total_chunks, total_embeddings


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

    corpus_embeddings = embeddings.astype("float32").copy()
    faiss.normalize_L2(corpus_embeddings)

    question_embedding = model.encode([question]).astype("float32")
    faiss.normalize_L2(question_embedding)

    dimension = corpus_embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(corpus_embeddings)

    scores, indices = index.search(question_embedding, top_n)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx != -1 and idx < len(indexed_chunks):
            results.append((idx, float(score)))
    return results


def search_bm25(question, indexed_chunks, top_n=8):
    if not indexed_chunks:
        return []

    tokenized_corpus = [
        re.sub(r"[^\w\s]", " ", chunk["text"]).split()
        for chunk in indexed_chunks
    ]
    bm25 = BM25Okapi(tokenized_corpus)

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
    rerank_scores = reranker_model.predict(pairs)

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