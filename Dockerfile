FROM python:3.11-slim

# Installer Tesseract + Poppler + langue française
RUN apt-get update && apt-get install -y \
    tesseract-ocr \
    tesseract-ocr-fra \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copie requirements AVANT le code (cache Docker optimisé)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copie tout le code
COPY . .

# Se placer dans le dossier de l'application
WORKDIR /app/procedure_search

# Variables d'environnement forcées (écrasent le .env si conflit)
ENV STREAMLIT_SERVER_ADDRESS=0.0.0.0
ENV STREAMLIT_SERVER_PORT=8501
ENV TESSERACT_CMD=/usr/bin/tesseract
ENV POPPLER_BIN=/usr/bin
ENV INDEX_DIR=/app/procedure_index
ENV PDF_FOLDER=/app/my_procedures
ENV EMBEDDING_MODEL=paraphrase-multilingual-MiniLM-L12-v2
ENV TZ=Indian/Antananarivo

EXPOSE 8501

# Rechargement auto quand le code change (utile en dev avec volume monté)
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.runOnSave=true"]