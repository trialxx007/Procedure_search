import os
import json
import glob
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from ocr import extract_text_ocr, clean_ocr_text
from chunking import split_into_sheets, guess_title, split_into_sentences_with_pages, group_sentences_into_chunks

def process_pdf(pdf_path):
    full_text = extract_text_ocr(pdf_path)
    full_text = clean_ocr_text(full_text)
    raw_sheets = split_into_sheets(full_text)

    results = []
    for sheet in raw_sheets:
        title = guess_title(sheet["text"])
        sentences = split_into_sentences_with_pages(sheet["text"], sheet["start_page"])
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
    embeddings = model.encode(texts) if texts else np.array([])
    return indexed_chunks, embeddings

def save_index(sheets, indexed_chunks, embeddings, index_dir):
    os.makedirs(index_dir, exist_ok=True)
    with open(os.path.join(index_dir, "sheets.json"), "w", encoding="utf-8") as f:
        json.dump(sheets, f, ensure_ascii=False, indent=2)
    with open(os.path.join(index_dir, "chunks.json"), "w", encoding="utf-8") as f:
        json.dump(indexed_chunks, f, ensure_ascii=False, indent=2)
    np.save(os.path.join(index_dir, "embeddings.npy"), embeddings)

def load_index(index_dir):
    sheets_path = os.path.join(index_dir, "sheets.json")
    chunks_path = os.path.join(index_dir, "chunks.json")
    embeddings_path = os.path.join(index_dir, "embeddings.npy")

    if all(os.path.exists(p) for p in [sheets_path, chunks_path, embeddings_path]):
        with open(sheets_path, "r", encoding="utf-8") as f:
            sheets = json.load(f)
        with open(chunks_path, "r", encoding="utf-8") as f:
            indexed_chunks = json.load(f)
        embeddings = np.load(embeddings_path)
        return sheets, indexed_chunks, embeddings
    return [], [], None

def update_index(pdf_folder, model, index_dir):
    existing_sheets, existing_chunks, existing_embeddings = load_index(index_dir)
    already_indexed_files = {s.get("source_file") for s in existing_sheets}

    pdf_paths = glob.glob(os.path.join(pdf_folder, "*.pdf"))
    new_files = [p for p in pdf_paths if os.path.basename(p) not in already_indexed_files]

    if not new_files:
        print("Index déjà à jour. Aucun nouveau PDF détecté.")
        return existing_sheets, existing_chunks, existing_embeddings

    print(f"{len(new_files)} nouveau(x) fichier(s) à traiter :")
    new_sheets = []
    for path in new_files:
        file_name = os.path.basename(path)
        print(f"  - {file_name} (OCR en cours...)")
        sheets = process_pdf(path)
        for s in sheets:
            s["source_file"] = file_name
        new_sheets.extend(sheets)

    total_sheets = existing_sheets + new_sheets
    new_indexed_chunks, new_embeddings = build_chunk_index(new_sheets, model)

    offset = len(existing_sheets)
    for c in new_indexed_chunks:
        c["sheet_index"] += offset

    if existing_embeddings is not None and len(existing_chunks) > 0:
        total_indexed_chunks = existing_chunks + new_indexed_chunks
        total_embeddings = np.vstack([existing_embeddings, new_embeddings])
    else:
        total_indexed_chunks = new_indexed_chunks
        total_embeddings = new_embeddings

    save_index(total_sheets, total_indexed_chunks, total_embeddings, index_dir)
    return total_sheets, total_indexed_chunks, total_embeddings

def search(question, indexed_chunks, embeddings, model, top_n=4):
    question_embedding = model.encode([question])
    similarities = cosine_similarity(question_embedding, embeddings)[0]
    sorted_indices = np.argsort(similarities)[::-1][:top_n]
    return [{"chunk": indexed_chunks[i], "score": float(similarities[i])} for i in sorted_indices]