"""Test 6 : isolation des visiteurs de la démo publique."""

from __future__ import annotations

import os
import time

import pytest
from langchain_core.documents import Document

from rag.sessions import new_session_id, purge_expired, safe_file_name, session_dir
from rag.vectorstore import add_documents, count_documents, get_vectorstore


@pytest.mark.parametrize("identifiant", ["", "../secret", "abc", "g" * 32, "A" * 32])
def test_identifiant_de_session_invalide_refuse(tmp_path, identifiant):
    with pytest.raises(ValueError):
        session_dir(identifiant, tmp_path)


def test_identifiant_genere_accepte(tmp_path):
    identifiant = new_session_id()

    assert session_dir(identifiant, tmp_path) == tmp_path / identifiant


@pytest.mark.parametrize(
    "nom, attendu",
    [
        ("../../etc/passwd", "passwd"),
        ("C:\\Users\\moi\\contrat.pdf", "contrat.pdf"),
        ("note.md", "note.md"),
        ("", "document"),
    ],
)
def test_nom_de_fichier_sans_chemin(nom, attendu):
    assert safe_file_name(nom) == attendu


def test_purge_ne_supprime_que_les_sessions_expirees(tmp_path):
    ancienne = tmp_path / new_session_id()
    recente = tmp_path / new_session_id()
    ancienne.mkdir()
    recente.mkdir()
    il_y_a_trois_heures = time.time() - 3 * 3600
    os.utime(ancienne, (il_y_a_trois_heures, il_y_a_trois_heures))

    supprimees = purge_expired(tmp_path, ttl_minutes=120)

    assert supprimees == 1
    assert not ancienne.exists()
    assert recente.exists()


def test_deux_visiteurs_ne_voient_pas_les_documents_de_l_autre(tmp_path, embeddings):
    def index_de(identifiant):
        return get_vectorstore(
            embeddings=embeddings,
            persist_directory=session_dir(identifiant, tmp_path) / "chroma",
            collection_name="docs",
        )

    alice, bob = index_de(new_session_id()), index_de(new_session_id())
    add_documents(
        alice,
        [
            Document(
                page_content="facture confidentielle : paiement de 9000 euros",
                metadata={"source": "/a/facture.md", "file_name": "facture.md", "chunk_index": 0},
            )
        ],
    )

    assert count_documents(alice) == 1
    assert count_documents(bob) == 0
    assert bob.similarity_search_with_relevance_scores("facture paiement", k=4) == []
