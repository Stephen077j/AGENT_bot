"""Recherche lexicale (BM25) — la moitié « mots-clés » de la recherche hybride.

Rôle : les embeddings retrouvent bien une idée reformulée, mal un terme
précis (« Kubernetes », « RAG », un numéro de facture). BM25 fait l'inverse.
Les deux classements sont ensuite fusionnés dans rag/pipeline.py.
Aucune dépendance : une quarantaine de lignes de Python suffisent.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

_WORD = re.compile(r"[a-z0-9]+")

# Mots vides français et anglais : ils apparaissent partout et n'aident pas
# à distinguer un passage d'un autre.
STOPWORDS = frozenset(
    """
    a au aux avec ce ces cet cette comment dans de des du elle en es est et il
    ils je la le les leur lui ma mais me mes moi mon ne nos notre nous on ou où
    par pas pour qu que quel quelle quelles quels qui sa se ses son sur ta te
    tes toi ton tu un une vos votre vous y ete etre avoir ai as ont sont deja
    the an and are as at be by do does did for from has have he her his how i
    in is it its of on or she that their them they this to was were what when
    where which who whom why will with you your not can could any been
    quand combien pourquoi quoi dont cela si tres tout tous toute plus
    """.split()
)

STEM_LENGTH = 6


def _strip_accents(text: str) -> str:
    return "".join(
        char for char in unicodedata.normalize("NFD", text) if unicodedata.category(char) != "Mn"
    )


def tokenize(text: str) -> list[str]:
    """Mots utiles d'un texte, en minuscules, sans accents, tronqués.

    La troncature à six lettres tient lieu de racinisation pour le français
    et l'anglais : « langues » et « langue », « contacter » et « contact »,
    « diplômé » et « diplôme » retombent sur le même jeton.
    """
    tokens = []
    for word in _WORD.findall(_strip_accents((text or "").lower())):
        if word in STOPWORDS or (len(word) < 2 and not word.isdigit()):
            continue
        # Pluriel simple : « LLMs » doit retrouver « LLM », « docs » « doc ».
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        tokens.append(word[:STEM_LENGTH])
    return tokens


class BM25:
    """Okapi BM25 sur une petite collection de textes tenue en mémoire."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.documents = [Counter(tokenize(text)) for text in texts]
        self.lengths = [sum(counts.values()) for counts in self.documents]
        self.average_length = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0

        document_frequency: Counter[str] = Counter()
        for counts in self.documents:
            document_frequency.update(counts.keys())
        total = len(self.documents)
        self.idf = {
            term: math.log(1 + (total - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    def scores(self, query: str) -> list[float]:
        """Score BM25 de chaque texte pour la requête (0 = aucun mot commun)."""
        terms = set(tokenize(query))
        results = []
        for counts, length in zip(self.documents, self.lengths):
            score = 0.0
            for term in terms:
                frequency = counts.get(term, 0)
                if not frequency:
                    continue
                norm = 1 - self.b + self.b * (length / self.average_length if self.average_length else 1)
                score += self.idf.get(term, 0.0) * frequency * (self.k1 + 1) / (
                    frequency + self.k1 * norm
                )
            results.append(score)
        return results


def overlap(query: str, text: str) -> int:
    """Nombre de mots utiles de la question présents dans le texte."""
    return len(set(tokenize(query)) & set(tokenize(text)))
