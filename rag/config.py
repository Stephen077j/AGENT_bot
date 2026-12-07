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


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on", "oui"}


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

# Recherche hybride : fusionne le classement vectoriel et un classement par
# mots-clés (BM25). Les embeddings retrouvent une idée reformulée, BM25 un
# terme exact (« Kubernetes », un numéro de facture) : les deux se complètent.
HYBRID_SEARCH = _env_bool("HYBRID_SEARCH", True)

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

# -- Hugging Face (Inference Providers) ------------------------------------
# Utilisé pour la démo hébergée : aucun serveur de modèle à maintenir. Le
# jeton est lu dans l'environnement (HF_TOKEN), jamais ici.
# Plusieurs modèles, essayés dans l'ordre : la disponibilité d'un modèle chez
# les fournisseurs change, la démo ne doit pas tomber pour autant.
HF_MODELS = [
    name.strip()
    for name in os.getenv(
        "HF_MODELS",
        "meta-llama/Llama-3.1-8B-Instruct,Qwen/Qwen2.5-7B-Instruct,"
        "mistralai/Mistral-7B-Instruct-v0.3",
    ).split(",")
    if name.strip()
]
HF_MAX_TOKENS = _env_int("HF_MAX_TOKENS", 500)
HF_TIMEOUT = _env_int("HF_TIMEOUT", 45)

# -- Modèle local llama.cpp (LLM_PROVIDER=llamacpp) -------------------------
# Un petit modèle GGUF exécuté sur le processeur : aucune clé, aucun coût.
# C'est le choix de la démo hébergée. 1,5 milliard de paramètres en 4 bits
# tient dans 1,1 Go et répond en une vingtaine de secondes sur 2 cœurs.
LOCAL_MODEL_REPO = os.getenv("LOCAL_MODEL_REPO", "Qwen/Qwen2.5-1.5B-Instruct-GGUF")
LOCAL_MODEL_FILE = os.getenv("LOCAL_MODEL_FILE", "qwen2.5-1.5b-instruct-q4_k_m.gguf")
# Chemin d'un fichier GGUF déjà présent ; sinon il est pris dans le cache
# Hugging Face (téléchargé à la construction de l'image).
LOCAL_MODEL_PATH = os.getenv("LOCAL_MODEL_PATH", "")
LOCAL_CONTEXT_TOKENS = _env_int("LOCAL_CONTEXT_TOKENS", 3072)
LOCAL_MAX_TOKENS = _env_int("LOCAL_MAX_TOKENS", 260)
LOCAL_THREADS = _env_int("LOCAL_THREADS", os.cpu_count() or 2)

# -- FastEmbed (embeddings locaux par défaut, ONNX, aucun serveur) ---------
# Modèle multilingue : les documents en français sont mal servis par les
# modèles "-en-" (bge-small-en, all-MiniLM-L6). Pour un corpus 100 % anglais,
# "BAAI/bge-small-en-v1.5" est plus léger et plus précis.
FASTEMBED_MODEL = os.getenv(
    "FASTEMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# --------------------------------------------------------------------------
# Démo publique hébergée
# --------------------------------------------------------------------------
# DEMO_MODE=1 : corpus de démonstration préchargé, documents des visiteurs
# isolés par session, index partagé en lecture seule.
DEMO_MODE = _env_bool("DEMO_MODE", False)
DEMO_DATA_DIR = Path(os.getenv("DEMO_DATA_DIR") or BASE_DIR / "demo_data")
SESSIONS_DIR = Path(os.getenv("SESSIONS_DIR") or BASE_DIR / ".sessions")
# Durée de vie des documents déposés par un visiteur, en minutes.
SESSION_TTL_MINUTES = _env_int("SESSION_TTL_MINUTES", 120)
MAX_UPLOAD_FILES = _env_int("MAX_UPLOAD_FILES", 3)
MAX_UPLOAD_MB = _env_int("MAX_UPLOAD_MB", 5)
# Nombre de réponses rédigées par le modèle par session ; au-delà, la démo
# passe en mode extractif pour ne pas épuiser le quota gratuit.
MAX_GENERATIONS_PER_SESSION = _env_int("MAX_GENERATIONS_PER_SESSION", 20)

# Si le modèle de génération est injoignable (pas de jeton, quota épuisé,
# panne), répondre quand même avec les phrases les plus proches de la
# question plutôt que d'afficher une erreur. Actif par défaut en démo.
EXTRACTIVE_FALLBACK = _env_bool("EXTRACTIVE_FALLBACK", DEMO_MODE)
EXTRACTIVE_MAX_SENTENCES = _env_int("EXTRACTIVE_MAX_SENTENCES", 3)
# Une phrase n'est citée en mode extractif que si elle partage au moins
# EXTRACTIVE_MIN_OVERLAP mots utiles avec la question, ou si sa similarité
# vectorielle atteint EXTRACTIVE_MIN_SCORE. Sinon le repli refuse de répondre
# plutôt que de citer du hors-sujet. Valeurs mesurées sur le corpus de démo
# avec le modèle multilingue par défaut (voir README > Limites connues).
EXTRACTIVE_MIN_OVERLAP = _env_int("EXTRACTIVE_MIN_OVERLAP", 2)
EXTRACTIVE_MIN_SCORE = _env_float("EXTRACTIVE_MIN_SCORE", 0.5)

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
