"""Fixtures partagées.

Rôle : fournir un backend d'embeddings déterministe (aucun téléchargement de
modèle) pour que les tests tournent hors-ligne, vite et sans flakiness.
"""

from __future__ import annotations

import math

import pytest
from langchain_core.embeddings import Embeddings

# Vocabulaire fermé : chaque texte devient un vecteur de comptage normalisé.
# Deux textes qui partagent des mots ont une similarité cosinus élevée ; deux
# textes disjoints tombent quasiment à zéro. Assez pour valider le seuillage.
VOCABULARY = [
    "python",
    "streamlit",
    "chroma",
    "cuisine",
    "recette",
    "tomate",
    "facture",
    "paiement",
]


class KeywordEmbeddings(Embeddings):
    """Embeddings jouets, déterministes et hors-ligne."""

    def _vector(self, text: str) -> list[float]:
        lowered = text.lower()
        counts = [float(lowered.count(word)) for word in VOCABULARY]
        # Dimension de biais : évite le vecteur nul (distance cosinus NaN)
        # pour un texte ne contenant aucun mot du vocabulaire.
        counts.append(1e-3)
        norm = math.sqrt(sum(value * value for value in counts)) or 1.0
        return [value / norm for value in counts]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


@pytest.fixture
def embeddings() -> KeywordEmbeddings:
    return KeywordEmbeddings()


@pytest.fixture
def vectorstore(tmp_path, embeddings):
    """Collection Chroma isolée dans un dossier temporaire."""
    from rag.vectorstore import get_vectorstore

    return get_vectorstore(
        embeddings=embeddings,
        persist_directory=tmp_path / "chroma",
        collection_name="test_collection",
    )
