"""Test 8 : chat model local (llama.cpp) — sans charger de vrai modèle."""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from rag.llm import get_llm, message_text
from rag.local_chat import LocalChat
from rag.pipeline import RagPipeline


class MoteurFactice:
    """Imite llama_cpp.Llama.create_chat_completion."""

    def __init__(self, reponse: str):
        self.reponse = reponse
        self.demandes: list[dict] = []

    def create_chat_completion(self, messages, **options):
        self.demandes.append({"messages": messages, **options})
        return {"choices": [{"message": {"content": self.reponse}}]}


def test_le_moteur_recoit_les_messages_au_format_chat():
    moteur = MoteurFactice("Paris [1]")
    llm = LocalChat(engine=moteur)

    reponse = llm.invoke([SystemMessage(content="consigne"), HumanMessage(content="question")])

    assert message_text(reponse) == "Paris [1]"
    assert moteur.demandes[0]["messages"] == [
        {"role": "system", "content": "consigne"},
        {"role": "user", "content": "question"},
    ]
    assert moteur.demandes[0]["temperature"] == 0.1
    assert llm.last_model  # affiché dans l'interface


def test_load_ne_recharge_pas_un_moteur_deja_present():
    moteur = MoteurFactice("ok")
    llm = LocalChat(engine=moteur)

    llm.load()

    assert llm.engine is moteur


def test_le_provider_llamacpp_ne_charge_rien_a_la_creation():
    llm = get_llm("llamacpp")

    assert isinstance(llm, LocalChat)
    assert llm.engine is None  # chargement paresseux : au premier appel


def test_reponse_vide_du_modele_local_devient_un_refus():
    from langchain_core.documents import Document

    class VectorStoreFactice:
        def similarity_search_with_relevance_scores(self, _query, k=4):
            return [
                (
                    Document(
                        page_content="Le paiement est dû sous trente jours.",
                        metadata={"source": "/d/f.md", "file_name": "f.md"},
                    ),
                    0.8,
                )
            ]

    pipeline = RagPipeline(
        vectorstore=VectorStoreFactice(), llm=LocalChat(engine=MoteurFactice(""))
    )

    answer = pipeline.answer("Quel est le délai de paiement ?")

    assert answer.grounded is False
    assert answer.mode == "none"
