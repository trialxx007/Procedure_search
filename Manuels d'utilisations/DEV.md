# 👨‍💻 DEV.md — Guide du Développeur

Ce document s'adresse aux développeurs et aux administrateurs techniques du projet pour la maintenance, la mise à jour des données et la compilation de l'application.

---

## 📁 Structure des fichiers Python (`.py`)

L'architecture du projet est modulaire et séparée par responsabilités :

├── config.py       # Configuration globale (chemins, modèles, paramètres)
├── main.py         # Script d'indexation et de vectorisation des documents
├── indexing.py     # Moteur de recherche vectorielle et calculs de similarité
├── ai.py           # Intégration du LLM et streaming de la réponse
├── app.py          # Interface utilisateur Streamlit et styles CSS
└── launcher.py     # Script d'entrée pour l'exécution et le packaging PyInstaller

### Détail des modules :

* **`config.py`** : Centralise les variables de configuration (ex: `EMBEDDING_MODEL_NAME`, chemins du dossier `index_data/`, paramètres du modèle). 
* **`main.py`** : Script exécuté pour lire les documents sources, extraire le texte, le découper en *chunks* et générer la matrice d'embeddings.
* **`indexing.py`** : Contient les fonctions de recherche sémantique. Il charge l'index et effectue les calculs de similarité cosinus (via `numpy`) entre la question posée et les *chunks*.
* **`ai.py`** : Gère la formulation du prompt RAG, la communication avec le modèle de langage (LLM) et la restitution sous forme de flux de texte (*stream*).
* **`app.py`** : Application Streamlit principale. Gère la mise en page web, les règles CSS personnalisées (mode sombre, suppression des bordures et conteneurs natifs) et l'interaction utilisateur.
* **`launcher.py`** : Lanceur principal de l'application. Il démarre le serveur Streamlit en arrière-plan et ouvre le navigateur web par défaut. C'est ce fichier qui sert de point d'entrée pour PyInstaller.

## 🛠️ Recompilation du Launcher
Pour régénérer l'exécutable autonome `Assistant Procedures.exe` après une modification :

```powershell
python -m PyInstaller --noconsole --onefile --name "Assistant Procedures" --icon="nom-du-fichier-logo.ico" --add-data "assets;assets" --exclude-module tkinter --exclude-module unittest .\launcher.py

---