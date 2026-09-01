# 👨‍💻 DEV.md — Guide du Développeur

> **Projet** : Assistant Procédures
> **Auteur** : RANDRIANAIVORAVELONA Toky Tiavina
> **Stack** : Python 3.11, Streamlit, Sentence-Transformers, FAISS, Groq API, Docker

---

## 📑 Table des matières

1. [Architecture du projet](#1-architecture-du-projet)
2. [Prérequis](#2-prérequis)
3. [Configuration](#3-configuration)
4. [Démarrage rapide (Docker)](#4-démarrage-rapide-docker)
5. [Mise à jour de l&#39;index](#5-mise-à-jour-de-lindex)
6. [Recompilation du launcher Windows](#6-recompilation-du-launcher-windows)
7. [Déploiement réseau](#7-déploiement-réseau)
8. [Troubleshooting](#8-troubleshooting)

---

## 1. Architecture du projet

```
Reading_procedures_git/
├── .streamlit/
│   └── config.toml              # Thème sombre natif Streamlit
├── procedure_search/
│   ├── config.py                # Variables globales (chemins, modèles, clés API)
│   ├── main.py                  # Script d'indexation incrémentale des PDFs
│   ├── indexing.py              # Moteur FAISS + BM25 + recherche hybride
│   ├── chunking.py              # Découpage des PDFs en chunks
│   ├── ocr.py                   # Extraction OCR (Tesseract + pdf2image)
│   ├── ai.py                    # Prompt RAG + appel API Groq (streaming)
│   ├── app.py                   # Interface Streamlit (UI + CSS minimal)
│   ├── assets/
│   │   └── logodef.png          # Logo affiché dans l'app
│   └── __pycache__/
├── my_procedures/               # 📁 PDFs sources (monté en volume Docker)
├── procedure_index/             # 📁 Index généré (chunks.json, embeddings.npy, sheets.json)
├── Dockerfile                   # Image Docker (Tesseract + Poppler + Python)
├── Makefile                     # Commandes build / run / stop / dev
├── .dockerignore                # Fichiers exclus de l'image
├── .env                         # Variables d'environnement (clé API, chemins)
├── requirements.txt             # Dépendances Python
├── launcher.py                  # Lanceur Windows (PyInstaller)
└── DEV.md                       # Ce fichier
```

### Détail des modules

| Fichier         | Rôle                                                                                                                           |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| `config.py`   | Centralise la config :`EMBEDDING_MODEL_NAME`, `INDEX_DIR`, `PDF_FOLDER`, `GROQ_API_KEY` via `python-dotenv`.          |
| `main.py`     | Indexation incrémentale : lit les PDFs non encore indexés, extrait le texte, génère les embeddings et sauvegarde l'index.   |
| `indexing.py` | Chargement de l'index + recherche hybride (FAISS + BM25 + re-ranking). Exporte`search_chunks()`.                              |
| `chunking.py` | Découpage des PDFs en chunks sémantiques avec métadonnées (source, pages).                                                  |
| `ocr.py`      | Extraction de texte depuis les PDFs scannés via`pdf2image` + `pytesseract`.                                                |
| `ai.py`       | Construction du prompt RAG détaillé (matrice de responsabilité, sources, traçabilité) et appel à l'API Groq en streaming. |
| `app.py`      | Application Streamlit : landing page (User / Direction), chat, panneau admin (upload + réindexation), thème sombre.           |
| `launcher.py` | Lanceur Windows : modifie le fichier`hosts` pour créer un nom de domaine local et ouvre le navigateur en mode app.           |

---

## 2. Prérequis

### Environnement de développement

- **Docker Desktop** + WSL2 (Windows) ou Docker natif (Linux)
- **Git** (pour versionner)
- **Make** (optionnel, sinon utiliser les commandes `docker` directement)

### Clés et accès

- Clé API **Groq** valide (`GROQ_API_KEY` dans le `.env`)
- (Optionnel) Compte HuggingFace si vous utilisez des modèles privés

---

## 3. Configuration

Créer un fichier `.env` à la racine du projet :

```bash
# API
GROQ_API_KEY=gsk_votre_cle_ici

# Chemins (relatifs depuis procedure_search/)
PDF_FOLDER=../my_procedures
INDEX_DIR=../procedure_index

# Modèle d'embeddings
EMBEDDING_MODEL=paraphrase-multilingual-MiniLM-L12-v2

# Code d'accès panneau Direction
ADMIN_CODE=direction2024

# Port Streamlit
STREAMLIT_SERVER_PORT=8501
```

> ⚠️ **Ne jamais commiter le `.env`** — il est exclu par `.gitignore` et `.dockerignore`.

---

## 4. Démarrage rapide (Docker)

### Première installation

```bash
# Build de l'image (5-10 min la première fois)
make build

# Lancement
make run
```

L'application est accessible sur :

- Local : http://localhost:8501
- Réseau local : http://IP_DU_PC:8501 (voir section 7)

### Commandes Make disponibles

| Commande       | Action                                           |
| -------------- | ------------------------------------------------ |
| `make build` | Build l'image Docker (cache optimisé)           |
| `make run`   | Démarre le conteneur en arrière-plan           |
| `make stop`  | Arrête et supprime le conteneur                 |
| `make quick` | Redémarre rapide (stop + run)                   |
| `make dev`   | Mode développement (code en volume, hot-reload) |
| `make logs`  | Affiche les logs en temps réel                  |
| `make shell` | Ouvre un shell dans le conteneur                 |
| `make clean` | Supprime l'image + volumes cache                 |

### Sans Make (Windows natif)

```powershell
# Build
docker build -t assistant-procedures .

# Run
docker run -d -p 8501:8501 --env-file .env -v "./my_procedures:/app/my_procedures" -v "./procedure_index:/app/procedure_index" --name assistant-procedures assistant-procedures
```

---

## 5. Mise à jour de l'index

### Méthode 1 : Panneau Direction (recommandé)

1. Se connecter en mode **Direction** (code défini dans `.env`)
2. Glisser-déposer le nouveau PDF dans le panneau latéral
3. Cliquer sur **🚀 Réindexer la base**
4. Rafraîchir la page (`F5`)

### Méthode 2 : Ligne de commande

```bash
# Ajouter les PDFs dans my_procedures/
# Puis exécuter dans WSL :
python procedure_search/main.py
```

> L'indexation est **incrémentale** : seuls les PDFs non encore indexés sont traités.

---

## 6. Recompilation du launcher Windows

Le launcher `.exe` permet aux utilisateurs Windows d'ouvrir l'application via un double-clic, sans connaître l'URL.

### Prérequis

```powershell
pip install pyinstaller
```

### Commande de build

```powershell
python -m PyInstaller `
  --noconsole `
  --onefile `
  --name "Assistant Procedures" `
  --icon="logodef.ico" `
  --exclude-module tkinter `
  --exclude-module unittest `
  .\launcher.py
```

L'exécutable est généré dans `dist/Assistant Procedures.exe`.

> **Note** : Le `launcher.py` modifie le fichier `hosts` de Windows (nécessite les droits admin) pour créer le domaine local `AssistantProcedure.mg`.

---

## 7. Déploiement réseau

### Accès depuis les autres PC

1. **Trouver l'IP du PC serveur** :

   ```powershell
   ipconfig | findstr "IPv4"
   ```
2. **Ouvrir le firewall Windows** (PowerShell admin) :

   ```powershell
   New-NetFirewallRule -DisplayName "Streamlit 8501" -Direction Inbound -LocalPort 8501 -Protocol TCP -Action Allow
   ```
3. **WSL2 uniquement** — Créer le port forwarding :

   ```powershell
   $wslIp = (wsl hostname -I).Trim().Split()[0]
   netsh interface portproxy add v4tov4 listenport=8501 listenaddress=0.0.0.0 connectport=8501 connectaddress=$wslIp
   ```
4. **URL à communiquer aux utilisateurs** :

   ```
   http://192.168.x.x:8501
   ```

### Mode Mirrored (WSL2 — Windows 11 22H2+)

Pour éviter le `netsh`, créer `C:\Users\%USERNAME%\.wslconfig` :

```ini
[wsl2]
networkingMode=mirrored
```

Puis `wsl --shutdown` et relancer.

---

## 8. Troubleshooting

| Problème                                   | Cause                                   | Solution                                                         |
| ------------------------------------------- | --------------------------------------- | ---------------------------------------------------------------- |
| `ModuleNotFoundError`                     | Lib manquante dans`requirements.txt`  | Ajouter et`make build`                                         |
| `Invalid API Key`                         | Clé Groq erronée/expirée             | Vérifier sur console.groq.com                                   |
| `L'index n'existe pas encore`             | `procedure_index/` vide ou mal monté | Vérifier le volume`-v ./procedure_index:/app/procedure_index` |
| Modèle re-téléchargé à chaque run      | Cache corrompu                          | `docker volume rm hf_cache torch_cache` puis `make run`      |
| Barre blanche en bas (navigateur)           | CSS Streamlit natif                     | Utiliser`.streamlit/config.toml` avec `base = "dark"`        |
| `JSONDecodeError` (sentence-transformers) | Cache HuggingFace incomplet             | Supprimer les volumes cache et relancer                          |

---

## 📩 Contact

**Développeur** : RANDRIANAIVORAVELONA Toky Tiavina

---

*Dernière mise à jour : Août 2026*
