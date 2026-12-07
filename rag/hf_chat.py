"""Chat model Hugging Face (Inference Providers) pour la démo hébergée.

Rôle : adapter `huggingface_hub.InferenceClient` à l'interface chat model de
LangChain, sans tirer `transformers` ni PyTorch dans l'image. Plusieurs
modèles sont essayés dans l'ordre : si le premier n'est plus servi ou si un
fournisseur est en panne, le suivant prend le relais.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from rag.config import HF_MAX_TOKENS, HF_MODELS, HF_TIMEOUT

logger = logging.getLogger(__name__)

_ROLES = {"system": "system", "human": "user", "ai": "assistant"}


def to_chat_messages(messages: list[BaseMessage]) -> list[dict[str, str]]:
    """Messages LangChain -> format `role` / `content` de l'API chat."""
    converted = []
    for message in messages:
        content = message.content
        if not isinstance(content, str):
            content = " ".join(
                block if isinstance(block, str) else str(block.get("text", ""))
                for block in content
            )
        converted.append({"role": _ROLES.get(message.type, "user"), "content": content})
    return converted


class HuggingFaceChat(BaseChatModel):
    """Appelle l'API chat de Hugging Face, avec repli sur d'autres modèles."""

    models: list[str] = Field(default_factory=lambda: list(HF_MODELS))
    max_tokens: int = HF_MAX_TOKENS
    timeout: int = HF_TIMEOUT
    # Client injectable : les tests passent un faux client, aucun appel réseau.
    client: Any = None
    # Modèle qui a effectivement répondu au dernier appel (affiché dans l'UI).
    last_model: str | None = None

    @property
    def _llm_type(self) -> str:
        return "huggingface-inference"

    def _client(self):
        if self.client is None:
            from huggingface_hub import InferenceClient

            token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
            self.client = InferenceClient(token=token, timeout=self.timeout)
        return self.client

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        payload = to_chat_messages(messages)
        client = self._client()
        errors: list[str] = []

        for model in self.models:
            try:
                response = client.chat_completion(
                    messages=payload,
                    model=model,
                    max_tokens=self.max_tokens,
                    # Température basse : on veut la fidélité aux extraits.
                    temperature=0.1,
                    stop=stop,
                )
                text = response.choices[0].message.content or ""
            except Exception as exc:  # modèle retiré, quota, fournisseur en panne
                logger.warning("Modèle %s indisponible : %s", model, exc)
                errors.append(f"{model} : {exc}")
                continue

            self.last_model = model
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content=text))],
                llm_output={"model": model},
            )

        raise RuntimeError(
            "Aucun modèle Hugging Face n'a répondu — " + " | ".join(errors)[:600]
        )
