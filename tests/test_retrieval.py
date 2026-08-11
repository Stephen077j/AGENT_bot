"""Test 2 : la recherche remonte le bon passage et filtre le bruit."""

from __future__ import annotations

from langchain_core.documents import Document

from rag.pipeline import RagPipeline, filter_by_relevance
from rag.vectorstore import add_documents, count_documents

DOCUMENTS = [
    Document(
        page_content="Pour lancer l'application, utilisez streamlit run app.py en python.",
        metadata={"source": "/data/guide.md", "file_name": "guide.md", "chunk_index": 0},
    ),
    Document(
        page_content="La recette de la sauce tomate demande des tomates et de la cuisine.",
        metadata={"source": "/data/recette.md", "file_name": "recette.md", "chunk_index": 0},
    ),
    Document(
        page_content="Le paiement de la facture est dû sous trente jours.",
        metadata={"source": "/data/facture.pdf", "file_name": "facture.pdf", "page": 2, "chunk_index": 0},
    ),
]


def test_indexation_puis_recherche_remonte_le_bon_document(vectorstore):
    ajoutes = add_documents(vectorstore, DOCUMENTS)
    assert ajoutes == 3
    assert count_documents(vectorstore) == 3

    resultats = vectorstore.similarity_search_with_relevance_scores("python streamlit", k=3)

    meilleur_document, meilleur_score = resultats[0]
    assert meilleur_document.metadata["file_name"] == "guide.md"
    assert meilleur_score > 0.5


def test_reindexation_ne_duplique_pas(vectorstore):
    add_documents(vectorstore, DOCUMENTS)
    add_documents(vectorstore, DOCUMENTS)  # même contenu => mêmes ids => upsert
    assert count_documents(vectorstore) == 3


def test_pipeline_filtre_les_passages_hors_sujet(vectorstore):
    add_documents(vectorstore, DOCUMENTS)
    pipeline = RagPipeline(vectorstore=vectorstore, llm=object(), top_k=3, relevance_threshold=0.3)

    pertinents = pipeline.retrieve("facture paiement")
    assert [p.file_name for p in pertinents] == ["facture.pdf"]
    assert pertinents[0].index == 1  # numérotation des citations, 1-based
    assert pertinents[0].page == 2  # métadonnée de page conservée

    # Question sans aucun mot du corpus : tout doit être écarté.
    assert pipeline.retrieve("astronomie galaxie nébuleuse") == []


def test_le_texte_du_passage_est_restitue_a_l_identique(vectorstore):
    add_documents(vectorstore, DOCUMENTS)
    pipeline = RagPipeline(vectorstore=vectorstore, llm=object(), top_k=1, relevance_threshold=0.1)

    passage = pipeline.retrieve("recette tomate")[0]
    assert passage.text == DOCUMENTS[1].page_content


def test_scores_bornes_entre_0_et_1(vectorstore):
    """Non-régression : en float32, une correspondance exacte donne 1.0000001,
    ce qui déclenche un UserWarning LangChain à chaque requête."""
    add_documents(vectorstore, DOCUMENTS)

    scores = [
        score
        for _, score in vectorstore.similarity_search_with_relevance_scores(
            "python streamlit", k=3
        )
    ]

    assert scores, "la recherche doit remonter des résultats"
    assert all(0.0 <= score <= 1.0 for score in scores), scores


def test_filter_by_relevance_renumerote_apres_filtrage():
    scored = [
        (Document(page_content="a", metadata={"file_name": "a.md"}), 0.9),
        (Document(page_content="b", metadata={"file_name": "b.md"}), 0.1),  # écarté
        (Document(page_content="c", metadata={"file_name": "c.md"}), 0.7),
    ]

    passages = filter_by_relevance(scored, threshold=0.5)

    assert [p.index for p in passages] == [1, 2]
    assert [p.file_name for p in passages] == ["a.md", "c.md"]
