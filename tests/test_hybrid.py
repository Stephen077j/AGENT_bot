"""Test 7 : recherche hybride — un terme exact est retrouvé même si les
embeddings ne le « voient » pas."""

from __future__ import annotations

from langchain_core.documents import Document

from rag.lexical import BM25, overlap, tokenize
from rag.pipeline import RagPipeline
from rag.vectorstore import add_documents


def _chunk(texte: str, index: int) -> Document:
    return Document(
        page_content=texte,
        metadata={"source": "/data/doc.md", "file_name": "doc.md", "chunk_index": index},
    )


def test_tokenize_retire_accents_mots_vides_et_tronque():
    assert tokenize("Quelles langues parle-t-il déjà ?") == ["langue", "parle"]
    assert tokenize("Il est diplômé") == tokenize("diplôme")


def test_bm25_classe_le_texte_qui_contient_le_terme_rare():
    index = BM25(
        [
            "Déploiement avec Docker et Kubernetes sur un serveur.",
            "Recette de cuisine à la tomate et au basilic.",
            "Facture et paiement sous trente jours.",
        ]
    )

    scores = index.scores("A-t-il utilisé Kubernetes ?")

    assert scores[0] > 0
    assert scores[1] == 0 and scores[2] == 0


def test_overlap_compte_les_mots_utiles_communs():
    assert overlap("Quelles langues parle-t-il ?", "Langues : français et anglais") == 1


def test_un_terme_absent_du_vocabulaire_des_embeddings_est_retrouve(vectorstore):
    # « kubernetes » n'est pas dans le vocabulaire des embeddings jouets : la
    # question n'a donc aucune dimension commune avec le chunk qui en parle,
    # et sa similarité vectorielle reste sous le seuil.
    add_documents(
        vectorstore,
        [
            _chunk("Recette de cuisine : tomate, basilic et huile d'olive.", 0),
            _chunk("Déploiement des services Python sur Kubernetes, avec mises à jour progressives.", 1),
            _chunk("La facture est réglée par paiement mobile.", 2),
        ],
    )

    dense = RagPipeline(vectorstore=vectorstore, llm=object(), hybrid=False)
    hybride = RagPipeline(vectorstore=vectorstore, llm=object(), hybrid=True)

    assert not any("Kubernetes" in p.text for p in dense.retrieve("Qui utilise Kubernetes ?"))
    trouves = hybride.retrieve("Qui utilise Kubernetes ?")
    assert any("Kubernetes" in p.text for p in trouves)


def test_question_sans_mot_commun_reste_filtree_par_le_seuil(vectorstore):
    add_documents(vectorstore, [_chunk("La facture est réglée par paiement mobile.", 0)])
    pipeline = RagPipeline(vectorstore=vectorstore, llm=object(), hybrid=True)

    assert pipeline.retrieve("Quelle est la capitale de l'Australie ?") == []


def test_tokenize_ramene_un_pluriel_court_au_singulier():
    assert tokenize("LLMs") == tokenize("LLM") == ["llm"]
    assert tokenize("process") == ["proces"]  # « ss » final : pas un pluriel
