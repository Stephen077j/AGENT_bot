"""Découpage des documents en chunks.

Rôle : transformer des Documents longs en passages de taille homogène, avec
un identifiant déterministe par chunk (permet une réindexation idempotente).
Taille et overlap viennent de rag.config, jamais de valeurs en dur.
"""

from __future__ import annotations

import hashlib

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.config import CHUNK_OVERLAP, CHUNK_SIZE, SEPARATORS


def chunk_id(source: str, index: int, content: str) -> str:
    """Identifiant stable = f(fichier, position, contenu).

    Réindexer un fichier inchangé réécrit les mêmes ids (upsert Chroma) au
    lieu de dupliquer les chunks. Si le contenu change, l'id change.
    """
    digest = hashlib.sha256(f"{source}|{index}|{content}".encode("utf-8"))
    return digest.hexdigest()[:32]


def split_documents(
    documents: list[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """Découpe une liste de Documents en chunks annotés.

    Les métadonnées du document parent (source, file_name, page) sont
    conservées, enrichies de `chunk_index` et `chunk_id`.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size doit être strictement positif")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap ne peut pas être négatif")
    if chunk_overlap >= chunk_size:
        # Sinon le splitter boucle / produit des chunks quasi identiques.
        raise ValueError("chunk_overlap doit être strictement inférieur à chunk_size")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=SEPARATORS,
        length_function=len,
        add_start_index=True,  # position du chunk dans le doc source
    )
    chunks = splitter.split_documents(documents)
    return _annotate(chunks)


def _annotate(chunks: list[Document]) -> list[Document]:
    counters: dict[str, int] = {}
    for chunk in chunks:
        source = chunk.metadata.get("source", "inconnu")
        index = counters.get(source, 0)
        counters[source] = index + 1
        chunk.metadata["chunk_index"] = index
        chunk.metadata["chunk_id"] = chunk_id(source, index, chunk.page_content)
    return chunks
