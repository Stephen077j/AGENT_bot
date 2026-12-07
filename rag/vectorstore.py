"""Accès au vector store ChromaDB persistant sur disque.

Rôle : créer/ouvrir la collection avec la bonne métrique de distance
(cosinus, indispensable pour que les scores de pertinence soient
interprétables et donc seuillables), et exposer add/count/reset.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rag.chunking import chunk_id
from rag.config import CHROMA_DIR, COLLECTION_NAME
from rag.embeddings import get_embeddings

logger = logging.getLogger(__name__)

# Un seul client Chroma par dossier pour tout le processus, créé sous verrou
# et gardé en vie. Chroma partage en interne un « système » par dossier et
# le libère quand le dernier client disparaît : deux fils qui ouvrent le
# même dossier pendant qu'un ancien client est libéré provoquent une
# KeyError (constaté sur un hébergeur qui exécute plusieurs sessions en
# parallèle). Un client unique et permanent supprime cette course.
_CLIENTS: dict[str, object] = {}
_CLIENT_LOCK = threading.Lock()


def get_client(persist_directory: Path | str | None = None):
    """Client Chroma persistant du dossier, unique dans le processus."""
    directory = Path(persist_directory or CHROMA_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    key = str(directory.resolve())
    with _CLIENT_LOCK:
        client = _CLIENTS.get(key)
        if client is None:
            import chromadb
            from chromadb.config import Settings

            client = chromadb.PersistentClient(
                path=key, settings=Settings(anonymized_telemetry=False)
            )
            _CLIENTS[key] = client
        return client


def _cosine_relevance(distance: float) -> float:
    """Distance cosinus Chroma (0..2) -> score de pertinence (0..1).

    Le bornage n'est pas cosmétique : en float32, une correspondance exacte
    donne une distance de -1.2e-7 au lieu de 0, donc un score de 1.0000001.
    LangChain émet alors un UserWarning à chaque requête concernée, ce qui
    inonde la console. On borne plutôt que de filtrer l'avertissement, pour
    ne pas masquer un vrai score hors bornes.
    """
    return max(0.0, min(1.0, 1.0 - distance))


def _check_metric(store: Chroma) -> None:
    """Avertit si une collection préexistante n'utilise pas le cosinus.

    `_cosine_relevance` suppose cette métrique. Une collection créée par une
    version antérieure du projet (ou à la main) pourrait être en L2, auquel
    cas les scores — et donc RELEVANCE_THRESHOLD — seraient faux.
    """
    try:
        space = (store._collection.metadata or {}).get("hnsw:space")
    except Exception:  # pragma: no cover
        return
    if space is not None and space != "cosine":
        logger.warning(
            "La collection '%s' utilise la métrique '%s' au lieu de 'cosine' : "
            "les scores de pertinence seront faussés. Lancez `python ingest.py --reset`.",
            store._collection.name,
            space,
        )


def get_vectorstore(
    embeddings: Embeddings | None = None,
    persist_directory: Path | str | None = None,
    collection_name: str | None = None,
) -> Chroma:
    """Ouvre (ou crée) la collection Chroma persistante.

    `hnsw:space=cosine` n'est appliqué qu'à la création de la collection.
    C'est ce qui permet à `similarity_search_with_relevance_scores` de
    renvoyer un score dans [0, 1] comparable au seuil RELEVANCE_THRESHOLD.
    Avec la métrique L2 par défaut, ce seuil n'aurait aucun sens.
    """
    store = Chroma(
        client=get_client(persist_directory),
        collection_name=collection_name or COLLECTION_NAME,
        embedding_function=embeddings or get_embeddings(),
        collection_metadata={"hnsw:space": "cosine"},
        relevance_score_fn=_cosine_relevance,
    )
    _check_metric(store)
    return store


def add_documents(store: Chroma, chunks: list[Document]) -> int:
    """Insère les chunks avec des ids déterministes (upsert => idempotent)."""
    if not chunks:
        return 0
    ids = [
        chunk.metadata.get("chunk_id")
        or chunk_id(
            chunk.metadata.get("source", "inconnu"),
            chunk.metadata.get("chunk_index", 0),
            chunk.page_content,
        )
        for chunk in chunks
    ]
    store.add_documents(chunks, ids=ids)
    return len(chunks)


def count_documents(store: Chroma) -> int:
    try:
        return store._collection.count()  # pas d'API publique côté LangChain
    except Exception as exc:  # pragma: no cover
        logger.warning("Comptage de la collection impossible : %s", exc)
        return 0


def delete_collection(name: str, persist_directory: Path | str | None = None) -> bool:
    """Supprime une collection par son nom. Renvoie False si elle n'existait pas."""
    try:
        get_client(persist_directory).delete_collection(name)
        return True
    except Exception:
        return False


def reset_collection(
    store: Chroma | None = None,
    persist_directory: Path | str | None = None,
    collection_name: str | None = None,
) -> None:
    """Vide l'index. Utilisé par `ingest.py --reset` et le bouton de l'UI.

    On supprime la collection, pas le dossier : le client Chroma du
    processus reste ouvert dessus.
    """
    if store is not None:
        try:
            store.delete_collection()
            return
        except Exception as exc:  # pragma: no cover
            logger.warning("delete_collection a échoué (%s), suppression par nom", exc)
    delete_collection(collection_name or COLLECTION_NAME, persist_directory)
