# 👨‍💻 DEV.md — Guide du Développeur

Ce document s'adresse aux développeurs et aux administrateurs techniques du projet pour la maintenance, la mise à jour des données et la compilation de l'application.

---

## 📁 Structure des fichiers Python (`.py`)

L'architecture du projet est modulaire et séparée par responsabilités :

```
├── config.py       # Configuration globale (chemins, modèles, paramètres)
├── main.py         # Script d'indexation et de vectorisation des documents
├── indexing.py     # Moteur de recherche vectorielle et calculs de similarité
├── ai.py           # Intégration du LLM et streaming de la réponse
├── app.py          # Interface utilisateur Streamlit et styles CSS
└── launcher.py     # Script d'entrée pour l'exécution et le packaging PyInstaller
```

### Détail des modules

- **`config.py`** : Centralise les variables de configuration (ex : `EMBEDDING_MODEL_NAME`, chemins du dossier `index_data/`, paramètres du modèle).
- **`main.py`** : Script exécuté pour lire les documents sources, extraire le texte, le découper en *chunks* et générer la matrice d'embeddings.
- **`indexing.py`** : Contient les fonctions de recherche sémantique. Il charge l'index et effectue les calculs de similarité cosinus (via `numpy`) entre la question posée et les *chunks*.
- **`ai.py`** : Gère la formulation du prompt RAG, la communication avec le modèle de langage (LLM) et la restitution sous forme de flux de texte (*stream*).
- **`app.py`** : Application Streamlit principale. Gère la mise en page web, les règles CSS personnalisées (mode sombre, suppression des bordures et conteneurs natifs) et l'interaction utilisateur.
- **`launcher.py`** : Lanceur principal de l'application. Il démarre le serveur Streamlit en arrière-plan et ouvre le navigateur web par défaut. C'est ce fichier qui sert de point d'entrée pour PyInstaller.

---

## 🛠️ Recompilation du Launcher

Pour régénérer l'exécutable autonome `Assistant Procedures.exe` après une modification :

```powershell
python -m PyInstaller --noconsole --onefile --name "Assistant Procedures" --icon="nom-du-fichier-logo.ico" --add-data "assets;assets" --exclude-module tkinter --exclude-module unittest .\launcher.py
```

---

## 🔄 Mise à jour de l'index de procédures

Pour ajouter de nouveaux documents à la base de connaissances :

1. Déposez les nouveaux fichiers PDF dans le dossier source configuré (`pdf_folder` dans `config.py`).
2. Exécutez le script d'indexation :
   ```powershell
   python main.py
   ```
3. Seuls les fichiers PDF non encore indexés seront traités (indexation incrémentale) — les documents déjà indexés ne sont pas retraités.
4. Une fois l'indexation terminée, relancez l'application pour que les nouvelles procédures soient prises en compte.

---

## ⚙️ Prérequis techniques

- Python 3.x avec les dépendances listées dans `requirements.txt`
- Tesseract OCR (avec le pack de langue français) installé sur la machine
- Poppler (pour la conversion PDF → image)
- Une clé API valide pour le LLM (stockée en variable d'environnement, jamais en dur dans le code)

---

## 📩 Contact

Pour toute question technique sur le projet, contactez :
**RANDRIANAIVORAVELONA Toky Tiavina**

---
---

# 👨‍💻 DEV.md — Developer Guide *(English version)*

This document is intended for developers and technical administrators of the project, covering maintenance, data updates, and application build/packaging.

---

## 📁 Python File Structure (`.py`)

The project's architecture is modular and separated by responsibility:

```
├── config.py       # Global configuration (paths, models, parameters)
├── main.py         # Document indexing and vectorization script
├── indexing.py     # Vector search engine and similarity calculations
├── ai.py           # LLM integration and response streaming
├── app.py          # Streamlit user interface and CSS styling
└── launcher.py     # Entry point script for execution and PyInstaller packaging
```

### Module details

- **`config.py`**: Centralizes configuration variables (e.g. `EMBEDDING_MODEL_NAME`, `index_data/` folder paths, model parameters).
- **`main.py`**: Script run to read source documents, extract text, split it into *chunks*, and generate the embeddings matrix.
- **`indexing.py`**: Contains the semantic search functions. Loads the index and computes cosine similarity (via `numpy`) between the user's question and the *chunks*.
- **`ai.py`**: Handles building the RAG prompt, communicating with the language model (LLM), and returning the response as a text stream.
- **`app.py`**: Main Streamlit application. Handles the web layout, custom CSS rules (dark mode, removal of native borders/containers), and user interaction.
- **`launcher.py`**: Main application launcher. Starts the Streamlit server in the background and opens the default web browser. This file serves as the entry point for PyInstaller.

---

## 🛠️ Rebuilding the Launcher

To regenerate the standalone `Assistant Procedures.exe` executable after a code change:

```powershell
python -m PyInstaller --noconsole --onefile --name "Assistant Procedures" --icon="logodef.ico" --exclude-module tkinter --exclude-module unittest .\launcher.py
```

---

## 🔄 Updating the Procedure Index

To add new documents to the knowledge base:

1. Drop the new PDF files into the configured source folder (`pdf_folder` in `config.py`).
2. Run the indexing script:
   ```powershell
   python main.py
   ```
3. Only PDF files not yet indexed will be processed (incremental indexing) — already-indexed documents are not reprocessed.
4. Once indexing is complete, restart the application so the new procedures are taken into account.

---

## ⚙️ Technical Requirements

- Python 3.x with the dependencies listed in `requirements.txt`
- Tesseract OCR (with the French language pack) installed on the machine
- Poppler (for PDF → image conversion)
- A valid API key for the LLM (stored as an environment variable, never hardcoded)

---

## 📩 Contact

For any technical questions about the project, contact:
**RANDRIANAIVORAVELONA Toky Tiavina**