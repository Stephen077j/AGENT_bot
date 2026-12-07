"""Test 5 : chat model Hugging Face — conversion des messages et repli de modèle."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from rag.hf_chat import HuggingFaceChat, to_chat_messages
from rag.llm import get_llm, message_text


class ClientFactice:
    """Imite InferenceClient.chat_completion ; certains modèles sont en panne."""

    def __init__(self, en_panne: set[str]):
        self.en_panne = en_panne
        self.appels: list[str] = []

    def chat_completion(self, messages, model, **_kwargs):
        self.appels.append(model)
        if model in self.en_panne:
            raise RuntimeError(f"{model} n'est plus servi")
        message = SimpleNamespace(content=f"réponse de {model} [1]")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def test_conversion_des_roles():
    messages = [
        SystemMessage(content="consigne"),
        HumanMessage(content="question"),
        AIMessage(content="réponse"),
    ]

    assert to_chat_messages(messages) == [
        {"role": "system", "content": "consigne"},
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "réponse"},
    ]


def test_le_modele_suivant_prend_le_relais():
    client = ClientFactice(en_panne={"modele-a"})
    llm = HuggingFaceChat(models=["modele-a", "modele-b"], client=client)

    reponse = llm.invoke([HumanMessage(content="question")])

    assert client.appels == ["modele-a", "modele-b"]
    assert message_text(reponse) == "réponse de modele-b [1]"
    assert llm.last_model == "modele-b"


def test_tous_les_modeles_en_panne_leve_une_erreur():
    client = ClientFactice(en_panne={"modele-a", "modele-b"})
    llm = HuggingFaceChat(models=["modele-a", "modele-b"], client=client)

    with pytest.raises(RuntimeError, match="Aucun modèle"):
        llm.invoke([HumanMessage(content="question")])


def test_sans_jeton_le_provider_refuse_de_demarrer(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACEHUB_API_TOKEN", raising=False)

    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        get_llm("huggingface")
