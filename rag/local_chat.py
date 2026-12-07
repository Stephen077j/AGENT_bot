"""Chat model local (llama.cpp) pour la démo hébergée.

Rôle : faire tourner un petit modèle de langage au format GGUF sur le
processeur de la machine, sans GPU, sans API externe et sans clé. C'est ce
qui permet à la démo de rédiger des réponses gratuitement : l'API
d'inférence de Hugging Face n'offre plus de crédits aux comptes gratuits.

Le modèle est chargé une seule fois et partagé entre les visiteurs.
llama.cpp n'accepte qu'une génération à la fois : un verrou met les
demandes en file.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from rag.config import (
    LOCAL_CONTEXT_TOKENS,
    LOCAL_MAX_TOKENS,
    LOCAL_MODEL_FILE,
    LOCAL_MODEL_PATH,
    LOCAL_MODEL_REPO,
    LOCAL_THREADS,
)
from rag.hf_chat import to_chat_messages

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()


def resolve_model_path() -> str:
    """Chemin du fichier GGUF : celui fourni, sinon le cache Hugging Face."""
    if LOCAL_MODEL_PATH and Path(LOCAL_MODEL_PATH).is_file():
        return str(LOCAL_MODEL_PATH)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=LOCAL_MODEL_REPO, filename=LOCAL_MODEL_FILE)


class LocalChat(BaseChatModel):
    """Modèle GGUF exécuté par llama.cpp, derrière l'interface de LangChain."""

    max_tokens: int = LOCAL_MAX_TOKENS
    context_tokens: int = LOCAL_CONTEXT_TOKENS
    threads: int = LOCAL_THREADS
    # Moteur injectable : les tests passent un faux moteur, rien n'est chargé.
    engine: Any = None
    last_model: str | None = None

    @property
    def _llm_type(self) -> str:
        return "llama-cpp"

    def load(self) -> None:
        """Charge le modèle en mémoire (une fois). Appelé au démarrage de la
        démo pour que le premier visiteur n'attende pas le chargement."""
        if self.engine is not None:
            return
        with _LOCK:
            if self.engine is not None:
                return
            try:
                from llama_cpp import Llama
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError(
                    "llama-cpp-python n'est pas installé — `pip install llama-cpp-python`, "
                    "ou choisissez un autre LLM_PROVIDER."
                ) from exc
            path = resolve_model_path()
            logger.info("Chargement du modèle local %s", path)
            self.engine = Llama(
                model_path=path,
                n_ctx=self.context_tokens,
                n_threads=self.threads,
                verbose=False,
            )

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.load()
        with _LOCK:
            response = self.engine.create_chat_completion(
                messages=to_chat_messages(messages),
                max_tokens=self.max_tokens,
                # Température basse : on veut la fidélité aux extraits.
                temperature=0.1,
                stop=stop,
            )
        text = response["choices"][0]["message"]["content"] or ""
        self.last_model = Path(LOCAL_MODEL_FILE).stem
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=text))],
            llm_output={"model": self.last_model},
        )
