# Image de la démo publique, pour tout hébergeur de conteneurs (port 7860).
# La démo en ligne tourne sur Streamlit Community Cloud, qui n'utilise pas ce
# fichier : voir cloud/streamlit_app.py.
FROM python:3.11-slim

# Outils de compilation : llama-cpp-python est compilé si aucune roue
# précompilée ne correspond à la plateforme.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential cmake \
    && rm -rf /var/lib/apt/lists/*

# Les Spaces exécutent le conteneur avec l'utilisateur 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    DEMO_MODE=1 \
    LLM_PROVIDER=llamacpp \
    EMBEDDING_PROVIDER=fastembed \
    FASTEMBED_CACHE_PATH=/home/user/.cache/fastembed \
    HF_HOME=/home/user/.cache/huggingface \
    CHUNK_SIZE=450 \
    CHUNK_OVERLAP=60 \
    TOP_K=3 \
    LOCAL_MAX_TOKENS=200 \
    CHROMA_DIR=/tmp/rag/chroma \
    SESSIONS_DIR=/tmp/rag/sessions \
    ANONYMIZED_TELEMETRY=False

WORKDIR /home/user/app

COPY --chown=user cloud/requirements.txt requirements-demo.txt
RUN pip install --no-cache-dir --user -r requirements-demo.txt

# Les deux modèles sont téléchargés à la construction de l'image : le
# premier visiteur n'attend ni les embeddings, ni le modèle de rédaction.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')" \
    && python -c "from huggingface_hub import hf_hub_download; hf_hub_download('Qwen/Qwen2.5-1.5B-Instruct-GGUF', 'qwen2.5-1.5b-instruct-q4_k_m.gguf')"

COPY --chown=user . .

EXPOSE 7860
# enableXsrfProtection/enableCORS : nécessaires pour que le dépôt de fichiers
# fonctionne derrière le proxy des Spaces (l'application est servie en iframe).
CMD ["streamlit", "run", "app.py", \
     "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true", \
     "--server.enableXsrfProtection=false", "--server.enableCORS=false", \
     "--server.maxUploadSize=5", "--browser.gatherUsageStats=false", \
     "--client.toolbarMode=minimal"]
