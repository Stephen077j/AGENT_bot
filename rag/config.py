"""Point unique de configuration.

Rôle : centraliser TOUTES les constantes réglables (taille des chunks,
overlap, seuil de pertinence, modèles, chemins). Aucune de ces valeurs ne
doit être réécrite en dur ailleurs dans le code.

Chaque constante a un défaut raisonnable et peut être surchargée par une
variable d'environnement (fichier .env).
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


# --------------------------------------------------------------------------
# Découpage (chunking)
# --------------------------------------------------------------------------
# CHUNK_SIZE en caractères (pas en tokens) : c'est ce que compte
# RecursiveCharacterTextSplitter, et ça évite de dépendre d'un tokenizer
# spécifique au modèle. ~1000 caractères ≈ 250 tokens : assez large pour
# qu'un paragraphe garde son sens, assez petit pour qu'un chunk cité reste
# lisible par l'utilisateur dans l'UI.
CHUNK_SIZE = _env_int("CHUNK_SIZE", 1000)

# ~15 % de recouvrement : une phrase coupée par une frontière de chunk reste
# présente en entier dans le chunk suivant. En dessous de 10 % on perd des
# réponses situées à cheval ; au-dessus de 25 % on duplique l'index pour rien.
CHUNK_OVERLAP = _env_int("CHUNK_OVERLAP", 150)

# Ordre de préférence des points de coupe : paragraphe > ligne > phrase > mot.
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

# --------------------------------------------------------------------------
# Chemins
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR") or BASE_DIR / "data")
CHROMA_DIR = Path(os.getenv("CHROMA_DIR") or BASE_DIR / ".chroma")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "documents")

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown"}

# --------------------------------------------------------------------------
# Recherche
# --------------------------------------------------------------------------
TOP_K = _env_int("TOP_K", 4)

# Score de pertinence minimal (0..1, ~= similarité cosinus) sous lequel un
# passage est jugé hors-sujet et écarté. Si TOUS les passages sont écartés,
# le pipeline répond "je ne trouve pas" sans même appeler le LLM.
# À calibrer selon le modèle d'embeddings : voir README > Limites connues.
RELEVANCE_THRESHOLD = _env_float("RELEVANCE_THRESHOLD", 0.25)

# --------------------------------------------------------------------------
# Providers
# --------------------------------------------------------------------------
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "fastembed").strip().lower()

# -- Anthropic -------------------------------------------------------------
# ID exact, sans suffixe de date. La clé n'est JAMAIS écrite ici : elle est
# lue depuis l'environnement par le SDK (voir rag/llm.py).
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-opus-5")
# Sur Claude Opus 5 le "thinking" est actif par défaut et max_tokens plafonne
# raisonnement + réponse. 4096 laisse de la marge pour une réponse citée.
ANTHROPIC_MAX_TOKENS = _env_int("ANTHROPIC_MAX_TOKENS", 4096)

# -- Ollama ----------------------------------------------------------------
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")

# -- FastEmbed (embeddings locaux par défaut, ONNX, aucun serveur) ---------
# Modèle multilingue : les documents en français sont mal servis par les
# modèles "-en-" (bge-small-en, all-MiniLM-L6). Pour un corpus 100 % anglais,
# "BAAI/bge-small-en-v1.5" est plus léger et plus précis.
FASTEMBED_MODEL = os.getenv(
    "FASTEMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# --------------------------------------------------------------------------
# Contrat de réponse
# --------------------------------------------------------------------------
# Jeton que le LLM doit renvoyer seul quand le contexte ne permet pas de
# répondre. Volontairement non-naturel pour ne jamais apparaître par hasard.
INSUFFICIENT_CONTEXT_TOKEN = "INFORMATION_ABSENTE"

NO_CONTEXT_MESSAGE = (
    "Je ne trouve pas d'information pertinente dans les documents indexés "
    "pour répondre à cette question."
)
