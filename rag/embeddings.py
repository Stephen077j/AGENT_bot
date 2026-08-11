"""Fabrique d'embeddings (vectorisation du texte).

Rôle : fournir un objet Embeddings LangChain sans dépendre d'une API payante.
Deux backends 100 % locaux : FastEmbed (ONNX, aucun serveur à lancer) et
Ollama. Anthropic ne propose pas d'API d'embeddings : cette couche reste
donc locale quel que soit le LLM choisi.
"""

from __future__ import annotations

from typing import Iterable

from langchain_core.embeddings import Embeddings

from rag.config import (
    EMBEDDING_PROVIDER,
    FASTEMBED_MODEL,
    OLLAMA_BASE_URL,
    OLLAMA_EMBEDDING_MODEL,
)


class FastEmbedEmbeddings(Embeddings):
    """Adaptateur minimal FastEmbed -> interface Embeddings de LangChain.

    FastEmbed tourne sur onnxruntime : pas de PyTorch, pas de serveur, le
    modèle est téléchargé une fois puis mis en cache localement.
    """

    def __init__(self, model_name: str = FASTEMBED_MODEL) -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "fastembed n'est pas installé — `pip install fastembed`, "
                "ou passez EMBEDDING_PROVIDER=ollama dans .env"
            ) from exc

        self.model_name = model_name
        try:
            self._model = TextEmbedding(model_name=model_name)
        except Exception as exc:
            raise RuntimeError(
                f"Modèle d'embeddings '{model_name}' indisponible ({exc}).\n"
                f"Modèles supportés : {_fastembed_model_names()}"
            ) from exc

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [list(map(float, vector)) for vector in self._model.embed(list(texts))]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def _fastembed_model_names() -> str:  # pragma: no cover - message d'erreur
    try:
        from fastembed import TextEmbedding

        names: Iterable = TextEmbedding.list_supported_models()
        # L'API a changé au fil des versions : dict puis dataclass.
        extracted = [
            m["model"] if isinstance(m, dict) else getattr(m, "model", str(m))
            for m in names
        ]
        return ", ".join(sorted(extracted))
    except Exception:
        return "(liste indisponible)"


def get_embeddings(provider: str | None = None) -> Embeddings:
    """Renvoie le backend d'embeddings configuré."""
    provider = (provider or EMBEDDING_PROVIDER).strip().lower()

    if provider == "fastembed":
        return FastEmbedEmbeddings()

    if provider == "ollama":
        try:
            from langchain_ollama import OllamaEmbeddings
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "langchain-ollama n'est pas installé — `pip install langchain-ollama`"
            ) from exc
        return OllamaEmbeddings(
            model=OLLAMA_EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL
        )

    raise ValueError(
        f"EMBEDDING_PROVIDER inconnu : '{provider}'. Valeurs possibles : fastembed, ollama"
    )
