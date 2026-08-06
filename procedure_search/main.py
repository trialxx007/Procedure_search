import os
from sentence_transformers import SentenceTransformer
from config import PDF_FOLDER, INDEX_DIR, EMBEDDING_MODEL_NAME
from indexing import update_index

def run_indexing():
    os.makedirs(PDF_FOLDER, exist_ok=True)
    os.makedirs(INDEX_DIR, exist_ok=True)

    print("🤖 Chargement du modèle d'embeddings...")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    print("📄 Vérification des documents et mise à jour de l'index...")
    sheets, indexed_chunks, _ = update_index(PDF_FOLDER, model, INDEX_DIR)
    
    print("\n✅ Indexation terminée !")
    print(f"📊 {len(sheets)} fiche(s) traitée(s) | {len(indexed_chunks)} extrait(s) indexé(s).")

if __name__ == "__main__":
    run_indexing()