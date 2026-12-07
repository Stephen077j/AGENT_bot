"""Test 4 : repli extractif — la démo répond même sans modèle de génération."""

from __future__ import annotations

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from rag.extractive import extractive_answer, split_sentences
from rag.pipeline import PipelineError, RagPipeline, SourcePassage


def _passage(index: int, texte: str) -> SourcePassage:
    return SourcePassage(
        index=index, text=texte, source="/data/doc.md", file_name="doc.md", score=0.8
    )


class LlmEnPanne:
    def invoke(self, _messages):
        raise RuntimeError("quota épuisé")


class LlmFactice:
    def __init__(self, reponse: str):
        self.reponse = reponse
        self.appels = 0

    def invoke(self, _messages):
        self.appels += 1
        return AIMessage(content=self.reponse)


class VectorStoreFactice:
    def __init__(self, resultats, embeddings=None):
        self.resultats = resultats
        self.embeddings = embeddings

    def similarity_search_with_relevance_scores(self, _query, k=4):
        return self.resultats[:k]


def _resultats():
    return [
        (
            Document(
                page_content=(
                    "La recette demande une tomate bien mûre et du basilic frais.\n"
                    "Le paiement de la facture est dû sous trente jours ouvrés."
                ),
                metadata={"source": "/data/doc.md", "file_name": "doc.md"},
            ),
            0.8,
        )
    ]


def test_split_sentences_retire_le_markdown_et_les_fragments():
    texte = "## Un titre de section assez long pour passer\n- Une première phrase assez longue pour compter.\nCourt.\n1. Une seconde phrase elle aussi assez longue."
    assert split_sentences(texte) == [
        "Une première phrase assez longue pour compter.",
        "Une seconde phrase elle aussi assez longue.",
    ]


def test_la_phrase_la_plus_proche_est_citee_en_premier(embeddings):
    passages = [
        _passage(1, "La recette demande une tomate bien mûre et du basilic frais."),
        _passage(2, "Le paiement de la facture est dû sous trente jours ouvrés."),
    ]

    texte = extractive_answer("Quand régler la facture ?", passages, embeddings, max_sentences=1)

    assert texte == "Le paiement de la facture est dû sous trente jours ouvrés. [2]"


def test_sans_embeddings_les_mots_communs_suffisent():
    passages = [_passage(1, "Une phrase suffisamment longue pour être retenue ici.")]

    assert extractive_answer("Quelle phrase est retenue ?", passages, None).endswith("[1]")


def test_question_sans_rapport_avec_les_passages_donne_un_refus(embeddings):
    passages = [_passage(1, "Le paiement de la facture est dû sous trente jours ouvrés.")]

    assert extractive_answer("Quel âge a le capitaine ?", passages, embeddings) == ""


def test_le_titre_de_section_sert_de_contexte_sans_etre_cite():
    passages = [_passage(1, "## Langues parlées\n\nFrançais, malagasy et anglais au quotidien.")]

    texte = extractive_answer("Quelles langues sont parlées ?", passages, None)

    assert texte == "Français, malagasy et anglais au quotidien. [1]"


def test_aucune_phrase_exploitable_renvoie_une_chaine_vide(embeddings):
    assert extractive_answer("question", [_passage(1, "Trop court.")], embeddings) == ""


def test_llm_en_panne_bascule_en_extractif(embeddings):
    pipeline = RagPipeline(
        vectorstore=VectorStoreFactice(_resultats(), embeddings),
        llm=LlmEnPanne(),
        extractive_fallback=True,
    )

    answer = pipeline.answer("Quand payer la facture ?")

    assert answer.grounded is True
    assert answer.mode == "extractive"
    assert "facture" in answer.text.split("\n\n")[0]
    assert answer.sources and answer.sources[0].file_name == "doc.md"


def test_llm_en_panne_sans_repli_remonte_une_erreur_lisible(embeddings):
    pipeline = RagPipeline(
        vectorstore=VectorStoreFactice(_resultats(), embeddings),
        llm=LlmEnPanne(),
        extractive_fallback=False,
    )

    with pytest.raises(PipelineError):
        pipeline.answer("Quand payer la facture ?")


def test_generate_false_n_appelle_jamais_le_llm(embeddings):
    llm = LlmFactice("Réponse rédigée [1].")
    pipeline = RagPipeline(
        vectorstore=VectorStoreFactice(_resultats(), embeddings), llm=llm
    )

    answer = pipeline.answer("Quand payer la facture ?", generate=False)

    assert llm.appels == 0
    assert answer.mode == "extractive"


def test_reponse_redigee_garde_le_mode_generated(embeddings):
    llm = LlmFactice("Sous trente jours ouvrés [1].")
    pipeline = RagPipeline(
        vectorstore=VectorStoreFactice(_resultats(), embeddings), llm=llm
    )

    answer = pipeline.answer("Quand payer la facture ?")

    assert answer.mode == "generated"
    assert llm.appels == 1


def test_reponse_creuse_du_modele_est_remplacee_par_une_citation(embeddings):
    # Un petit modèle répond parfois « [1] » et rien d'autre.
    pipeline = RagPipeline(
        vectorstore=VectorStoreFactice(_resultats(), embeddings), llm=LlmFactice("[1]")
    )

    answer = pipeline.answer("Quand payer la facture ?")

    assert answer.mode == "extractive"
    assert "facture" in answer.text


def test_refus_du_modele_rattrape_quand_la_reponse_est_dans_les_extraits(embeddings):
    from rag.config import INSUFFICIENT_CONTEXT_TOKEN

    pipeline = RagPipeline(
        vectorstore=VectorStoreFactice(_resultats(), embeddings),
        llm=LlmFactice(INSUFFICIENT_CONTEXT_TOKEN),
        rescue_refusals=True,
    )

    assert pipeline.answer("Quand payer la facture ?").mode == "extractive"


def test_refus_du_modele_respecte_par_defaut(embeddings):
    from rag.config import INSUFFICIENT_CONTEXT_TOKEN

    pipeline = RagPipeline(
        vectorstore=VectorStoreFactice(_resultats(), embeddings),
        llm=LlmFactice(INSUFFICIENT_CONTEXT_TOKEN),
    )

    assert pipeline.answer("Quand payer la facture ?").grounded is False


def test_refus_maintenu_quand_rien_ne_correspond_a_la_question(embeddings):
    from rag.config import INSUFFICIENT_CONTEXT_TOKEN

    pipeline = RagPipeline(
        vectorstore=VectorStoreFactice(_resultats(), embeddings),
        llm=LlmFactice(INSUFFICIENT_CONTEXT_TOKEN),
        rescue_refusals=True,
    )

    assert pipeline.answer("Quel âge a le capitaine ?").grounded is False
