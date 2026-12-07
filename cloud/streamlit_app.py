"""Point d'entrée de la démo hébergée (Streamlit Community Cloud).

Rôle : fixer la configuration de la démo publique, puis lancer app.py.
L'hébergeur ne lit pas de Dockerfile : les réglages qui s'y trouvent sont
repris ici. Une variable déjà définie dans l'environnement garde la priorité.
"""

from __future__ import annotations

import os
import runpy
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = Path(tempfile.gettempdir()) / "rag-demo"

DEFAULTS = {
    "DEMO_MODE": "1",
    "LLM_PROVIDER": "llamacpp",
    "EMBEDDING_PROVIDER": "fastembed",
    # Le modèle d'embeddings tronque à 128 tokens : passages courts.
    "CHUNK_SIZE": "450",
    "CHUNK_OVERLAP": "60",
    # Trois passages et 200 tokens : le modèle tourne sur deux cœurs partagés.
    "TOP_K": "3",
    "LOCAL_MAX_TOKENS": "200",
    "LOCAL_THREADS": "2",
    "CHROMA_DIR": str(WORK / "chroma"),
    "SESSIONS_DIR": str(WORK / "sessions"),
    "ANONYMIZED_TELEMETRY": "False",
}
for name, value in DEFAULTS.items():
    os.environ.setdefault(name, value)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
