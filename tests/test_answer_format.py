"""Test 3 : format de réponse — citations, sources attachées, refus honnête."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage

from rag.config import INSUFFICIENT_CONTEXT_TOKEN, NO_CONTEXT_MESSAGE
from rag.llm import message_text
from rag.pipeline import RagPipeline, SourcePassage, build_answer, parse_citations


def _passage(index: int, nom: str = "doc.md") -> SourcePassage:
    return SourcePassage(
        index=index,
        text=f"contenu {index}",
        source=f"/data/{nom}",
        file_name=nom,
        score=0.8,
    )


class LlmFactice:
    """Renvoie une réponse figée et enregistre s'il a été appelé."""

    def __init__(self, reponse):
        self.reponse = reponse
        self.appels = 0

    def invoke(self, _messages):
        self.appels += 1
        return AIMessage(content=self.reponse)


# --- Analyse des citations ------------------------------------------------
@pytest.mark.parametrize(
    "texte, attendu",
    [
        ("Réponse [1].", {1}),
        ("D'après [1] et [3].", {1, 3}),
        ("Voir [1][2].", {1, 2}),
        ("Voir [1, 2].", {1, 2}),
        ("Aucune citation ici.", set()),
    ],
)
def test_parse_citations(texte, attendu):
    assert parse_citations(texte) == attendu


# --- Construction de la réponse ------------------------------------------
def test_seules_les_sources_citees_sont_exposees():
    passages = [_passage(1, "a.md"), _passage(2, "b.md"), _passage(3, "c.md")]

    answer = build_answer("Le délai est de 30 jours [2].", passages)

    assert answer.grounded is True
    assert [s.index for s in answer.sources] == [2]
    assert len(answer.retrieved) == 3  # les candidats restent consultables


def test_reponse_sans_citation_retombe_sur_tous_les_passages():
    # Garde-fou : une réponse n'est jamais affichée « en l'air ».
    passages = [_passage(1), _passage(2)]

    answer = build_answer("Le délai est de 30 jours.", passages)

    assert answer.sources == answer.retrieved
    assert len(answer.sources) == 2


def test_sentinelle_produit_un_refus_sans_source():
    answer = build_answer(INSUFFICIENT_CONTEXT_TOKEN, [_passage(1)])

    assert answer.grounded is False
    assert answer.text == NO_CONTEXT_MESSAGE
    assert answer.sources == ()


def test_reponse_vide_traitee_comme_un_refus():
    answer = build_answer("   ", [_passage(1)])

    assert answer.grounded is False
    assert answer.text == NO_CONTEXT_MESSAGE


# --- Extraction du texte du modèle ---------------------------------------
def test_message_text_gere_les_blocs_de_contenu():
    """Avec le raisonnement étendu, .content est une liste de blocs typés."""
    message = AIMessage(
        content=[
            {"type": "thinking", "thinking": ""},
            {"type": "text", "text": "La réponse est 42 [1]."},
        ]
    )
    assert message_text(message) == "La réponse est 42 [1]."


def test_message_text_gere_une_chaine_simple():
    assert message_text(AIMessage(content="  réponse  ")) == "réponse"


# --- Pipeline de bout en bout (sans vector store réel) -------------------
class VectorStoreFactice:
    def __init__(self, resultats):
        self.resultats = resultats

    def similarity_search_with_relevance_scores(self, _query, k=4):
        return self.resultats[:k]


def test_aucun_passage_pertinent_court_circuite_le_llm():
    llm = LlmFactice("réponse inventée")
    pipeline = RagPipeline(vectorstore=VectorStoreFactice([]), llm=llm)

    answer = pipeline.answer("question hors-sujet")

    assert answer.grounded is False
    assert answer.text == NO_CONTEXT_MESSAGE
    assert llm.appels == 0, "le LLM ne doit pas être appelé sans contexte pertinent"


def test_reponse_complete_de_bout_en_bout():
    from langchain_core.documents import Document

    resultats = [
        (
            Document(
                page_content="Le paiement est dû sous 30 jours.",
                metadata={"source": "/data/f.pdf", "file_name": "f.pdf", "page": 2},
            ),
            0.82,
        )
    ]
    llm = LlmFactice("Le paiement est dû sous 30 jours [1].")
    pipeline = RagPipeline(vectorstore=VectorStoreFactice(resultats), llm=llm)

    answer = pipeline.answer("Quel est le délai de paiement ?")

    assert answer.grounded is True
    assert llm.appels == 1
    assert len(answer.sources) == 1
    source = answer.sources[0]
    assert source.file_name == "f.pdf"
    assert source.page == 2
    assert source.origin == "f.pdf, page 2"
    assert source.text == "Le paiement est dû sous 30 jours."


def test_question_vide_ne_declenche_aucune_recherche():
    llm = LlmFactice("bonjour")
    pipeline = RagPipeline(vectorstore=VectorStoreFactice([]), llm=llm)

    answer = pipeline.answer("   ")

    assert answer.grounded is False
    assert llm.appels == 0


def test_sentinelle_reconnue_quelle_que_soit_la_casse():
    answer = build_answer("Information_ABSENTE", [_passage(1)])

    assert answer.grounded is False
    assert answer.text == NO_CONTEXT_MESSAGE
