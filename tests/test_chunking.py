"""Test 1 : le découpage respecte taille/overlap et préserve les métadonnées."""

from __future__ import annotations

import pytest
from langchain_core.documents import Document

from rag.chunking import chunk_id, split_documents


def _document(text: str, **metadata) -> Document:
    base = {"source": "/data/exemple.md", "file_name": "exemple.md"}
    return Document(page_content=text, metadata={**base, **metadata})


def test_chunks_respectent_la_taille_maximale():
    long_text = "\n\n".join(f"Paragraphe {i}. " + "mot " * 60 for i in range(20))

    chunks = split_documents([_document(long_text)], chunk_size=300, chunk_overlap=50)

    assert len(chunks) > 1, "un texte long doit être découpé"
    # Le splitter ne peut pas couper plus fin qu'un séparateur : on tolère un
    # léger dépassement, mais pas un chunk qui ignorerait le paramètre.
    assert all(len(chunk.page_content) <= 360 for chunk in chunks)


def test_overlap_preserve_la_continuite():
    # Texte sans double saut de ligne : le splitter coupe sur l'espace, ce qui
    # rend le recouvrement observable de façon fiable.
    text = " ".join(f"mot{i}" for i in range(400))

    chunks = split_documents([_document(text)], chunk_size=200, chunk_overlap=60)

    fin_du_premier = chunks[0].page_content[-40:]
    debut_du_second = chunks[1].page_content[:100]
    mots_partages = set(fin_du_premier.split()) & set(debut_du_second.split())
    assert mots_partages, "l'overlap doit faire réapparaître la fin du chunk précédent"


def test_metadonnees_du_parent_conservees_et_enrichies():
    chunks = split_documents(
        [_document("phrase. " * 200, page=7)], chunk_size=200, chunk_overlap=20
    )

    for position, chunk in enumerate(chunks):
        assert chunk.metadata["source"] == "/data/exemple.md"
        assert chunk.metadata["file_name"] == "exemple.md"
        assert chunk.metadata["page"] == 7  # la page du PDF doit survivre
        assert chunk.metadata["chunk_index"] == position
        assert len(chunk.metadata["chunk_id"]) == 32


def test_id_deterministe_pour_une_reindexation_idempotente():
    # Même contenu -> même id (upsert au lieu de doublon dans Chroma).
    assert chunk_id("/a.md", 0, "bonjour") == chunk_id("/a.md", 0, "bonjour")
    # Contenu modifié -> id différent.
    assert chunk_id("/a.md", 0, "bonjour") != chunk_id("/a.md", 0, "bonsoir")


def test_parametres_incoherents_rejetes():
    with pytest.raises(ValueError):
        split_documents([_document("texte")], chunk_size=100, chunk_overlap=100)


def test_document_vide_ne_produit_aucun_chunk():
    assert split_documents([]) == []
