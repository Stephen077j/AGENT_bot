"""Test 6 : isolation des visiteurs de la démo publique."""

from __future__ import annotations

import os
import time

import pytest
from langchain_core.documents import Document

from rag.sessions import (
    collection_name,
    new_session_id,
    purge_expired,
    safe_file_name,
    session_dir,
)
from rag.vectorstore import (
    add_documents,
    count_documents,
    delete_collection,
    get_client,
    get_vectorstore,
)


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
    # Même base, une collection par visiteur : c'est le montage de la démo.
    def index_de(identifiant):
        return get_vectorstore(
            embeddings=embeddings,
            persist_directory=tmp_path / "chroma",
            collection_name=collection_name(identifiant),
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


def test_un_seul_client_chroma_par_dossier(tmp_path):
    # Ouvrir deux fois le même dossier doit rendre le même client : c'est ce
    # qui évite la KeyError de Chroma quand plusieurs sessions démarrent.
    assert get_client(tmp_path / "chroma") is get_client(tmp_path / "chroma")
    assert get_client(tmp_path / "chroma") is not get_client(tmp_path / "autre")


def test_ouvertures_simultanees_du_meme_dossier(tmp_path, embeddings):
    import threading

    erreurs: list[Exception] = []

    def ouvrir(numero: int) -> None:
        try:
            get_vectorstore(
                embeddings=embeddings,
                persist_directory=tmp_path / "chroma",
                collection_name=f"collection_{numero % 3}",
            )
        except Exception as exc:  # la course d'origine levait une KeyError
            erreurs.append(exc)

    fils = [threading.Thread(target=ouvrir, args=(n,)) for n in range(12)]
    for fil in fils:
        fil.start()
    for fil in fils:
        fil.join()

    assert erreurs == []


def test_purge_supprime_aussi_la_collection_de_la_session(tmp_path, embeddings):
    identifiant = new_session_id()
    racine, base = tmp_path / "sessions", tmp_path / "chroma"
    session_dir(identifiant, racine).mkdir(parents=True)
    store = get_vectorstore(
        embeddings=embeddings, persist_directory=base, collection_name=collection_name(identifiant)
    )
    add_documents(
        store,
        [Document(page_content="facture", metadata={"source": "/a.md", "file_name": "a.md", "chunk_index": 0})],
    )
    vieux = time.time() - 3 * 3600
    os.utime(session_dir(identifiant, racine), (vieux, vieux))

    purge_expired(
        racine, ttl_minutes=120, on_remove=lambda sid: delete_collection(collection_name(sid), base)
    )

    noms = [collection.name for collection in get_client(base).list_collections()]
    assert collection_name(identifiant) not in noms


def test_nom_de_collection_refuse_un_identifiant_invalide():
    with pytest.raises(ValueError):
        collection_name("../secret")
