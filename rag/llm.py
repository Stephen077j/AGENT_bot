"""Fabrique du modèle de génération.

Rôle : renvoyer un chat model LangChain selon LLM_PROVIDER — `ollama`
(local, gratuit), `anthropic` ou `huggingface` (clé lue depuis
l'environnement, jamais en dur). Contient aussi l'extraction robuste du texte d'une réponse, qui
peut arriver sous forme de blocs (thinking + text) et non de simple chaîne.
"""

from __future__ import annotations

import os

from langchain_core.language_models import BaseChatModel

from rag.config import (
    ANTHROPIC_MAX_TOKENS,
    ANTHROPIC_MODEL,
    LLM_PROVIDER,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
)


def get_llm(provider: str | None = None) -> BaseChatModel:
    provider = (provider or LLM_PROVIDER).strip().lower()

    if provider == "ollama":
        try:
            from langchain_ollama import ChatOllama
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "langchain-ollama n'est pas installé — `pip install langchain-ollama`"
            ) from exc
        # Ollama accepte temperature : 0 pour maximiser la fidélité aux extraits.
        return ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, temperature=0)

    if provider == "anthropic":
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY absente de l'environnement. "
                "Renseignez-la dans .env, ou repassez LLM_PROVIDER=ollama."
            )
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "langchain-anthropic n'est pas installé — `pip install langchain-anthropic`"
            ) from exc

        # ATTENTION : ne PAS passer temperature / top_p / top_k.
        # Ces paramètres ont été retirés sur Claude Opus 5 et provoquent une
        # erreur 400. Le comportement se pilote par le prompt (rag/prompts.py).
        return ChatAnthropic(
            model=ANTHROPIC_MODEL,
            max_tokens=ANTHROPIC_MAX_TOKENS,
            timeout=120,
        )

    if provider == "huggingface":
        if not (os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")):
            raise RuntimeError(
                "HF_TOKEN absent de l'environnement. Ajoutez-le au fichier .env "
                "ou aux secrets de l'hébergeur, ou repassez LLM_PROVIDER=ollama."
            )
        from rag.hf_chat import HuggingFaceChat

        return HuggingFaceChat()

    if provider == "llamacpp":
        from rag.local_chat import LocalChat

        return LocalChat()

    raise ValueError(
        f"LLM_PROVIDER inconnu : '{provider}'. "
        "Valeurs possibles : ollama, anthropic, huggingface, llamacpp"
    )


def message_text(message) -> str:
    """Extrait le texte d'une réponse de chat model.

    Nécessaire car `.content` n'est pas toujours une chaîne : avec le
    raisonnement étendu (actif par défaut sur Claude Opus 5), c'est une
    liste de blocs typés dont seul `text` nous intéresse. Un simple
    `str(response.content)` renverrait la représentation Python de la liste.
    """
    content = getattr(message, "content", message)

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "\n".join(part for part in parts if part).strip()

    return str(content).strip()
