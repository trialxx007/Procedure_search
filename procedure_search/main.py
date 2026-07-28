import os
from sentence_transformers import SentenceTransformer
from config import PDF_FOLDER, INDEX_DIR, EMBEDDING_MODEL_NAME
from indexing import update_index, search
from ai import generate_ai_response

def ask_question(question, indexed_chunks, embeddings, model, threshold=0.25, top_n=4):
    results = search(question, indexed_chunks, embeddings, model, top_n=top_n)
    relevant_results = [r for r in results if r["score"] >= threshold]

    if not relevant_results:
        print(f"\n❌ Aucune information trouvée pour : '{question}'")
        return

    print(f"\n🔍 Recherche relative à : '{question}'...")
    chunks = [r["chunk"] for r in relevant_results]

    print("🤖 Génération de la réponse...\n")
    reponse_ia = generate_ai_response(question, chunks)

    print("=" * 70)
    print("💬 RÉPONSE :")
    print("=" * 70)
    print(reponse_ia)
    print("\n" + "-" * 70)

    print("📚 Sources consultées :")
    sources_vues = set()
    for c in chunks:
        fichier = c.get('source_file', '?')
        pages = ", ".join(str(p) for p in c.get('pages', []))
        source_id = f"- {fichier} (Page {pages})"
        if source_id not in sources_vues:
            print(source_id)
            sources_vues.add(source_id)
    print("=" * 70 + "\n")


if __name__ == "__main__":
    os.makedirs(PDF_FOLDER, exist_ok=True)

    print("Chargement du modèle d'embeddings...")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    sheets, indexed_chunks, embeddings = update_index(PDF_FOLDER, model, INDEX_DIR)
    print(f"\n✅ Base prête : {len(sheets)} fiches et {len(indexed_chunks)} chunks disponibles.")

    if indexed_chunks:
        # Posez votre question ici
        query = "Comment mettre à jour les tableaux de suivis point clients ?"
        ask_question(query, indexed_chunks, embeddings, model)