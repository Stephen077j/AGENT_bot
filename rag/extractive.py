"""Réponse extractive : le repli quand aucun modèle de génération ne répond.

Rôle : au lieu d'afficher une erreur (pas de jeton, quota épuisé, panne du
fournisseur), renvoyer les phrases des passages retrouvés qui répondent le
mieux à la question, chacune avec sa référence [n]. Rien n'est rédigé ni
reformulé : c'est du texte exact, donc impossible à halluciner.

Une phrase n'est citée que si elle partage assez de mots avec la question,
ou si elle en est très proche par le sens. Sinon le repli refuse de
répondre : sans modèle pour juger, mieux vaut un refus qu'une citation
hors-sujet.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from rag.config import (
    EXTRACTIVE_MAX_SENTENCES,
    EXTRACTIVE_MIN_OVERLAP,
    EXTRACTIVE_MIN_SCORE,
)
from rag.lexical import tokenize

# Coupe après une ponctuation forte suivie d'un espace, ou à chaque ligne.
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?…])\s+|\n+")
_MARKDOWN_PREFIX = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_HEADING = re.compile(r"^\s*#{1,6}\s+(.*)$")
MIN_SENTENCE_CHARS = 25


@dataclass(frozen=True)
class Sentence:
    text: str
    passage: int  # numéro [n] du passage d'origine
    heading: str = ""  # titre de section qui précède la phrase, pour le contexte


def split_passage(text: str, passage: int = 0) -> list[Sentence]:
    """Phrases exploitables d'un passage, avec le titre de leur section.

    Un titre Markdown n'est jamais cité (il annonce un contenu, il ne répond
    à rien), mais il est gardé comme contexte : « Français, malagasy,
    anglais » ne contient pas le mot « langues », son titre si.
    """
    sentences: list[Sentence] = []
    heading = ""
    for raw in _SENTENCE_SPLIT.split(text or ""):
        title = _HEADING.match(raw)
        if title:
            heading = title.group(1).strip()
            continue
        sentence = _MARKDOWN_PREFIX.sub("", raw).strip()
        if len(sentence) >= MIN_SENTENCE_CHARS:
            sentences.append(Sentence(sentence, passage, heading))
    return sentences


def split_sentences(text: str) -> list[str]:
    """Phrases exploitables d'un passage, sans le balisage Markdown."""
    return [sentence.text for sentence in split_passage(text)]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def extractive_answer(
    question: str,
    passages,
    embeddings=None,
    max_sentences: int = EXTRACTIVE_MAX_SENTENCES,
    min_score: float = EXTRACTIVE_MIN_SCORE,
    min_overlap: int = EXTRACTIVE_MIN_OVERLAP,
) -> str:
    """Les `max_sentences` phrases qui répondent le mieux, citées.

    Une phrase est retenue si elle partage au moins `min_overlap` mots utiles
    avec la question (un seul si la question n'en contient qu'un), ou si sa
    similarité vectorielle atteint `min_score`. Renvoie une chaîne vide si
    aucune phrase ne passe : l'appelant en fait un refus.

    `embeddings` est le même modèle que celui de l'index. S'il est absent ou
    en erreur, seuls les mots communs comptent.
    """
    candidates: list[Sentence] = []
    for passage in passages:
        candidates.extend(split_passage(passage.text, passage.index))
    if not candidates:
        return ""

    terms = set(tokenize(question))
    required = min(min_overlap, len(terms)) if terms else min_overlap
    shared = [
        len(terms & set(tokenize(f"{sentence.heading} {sentence.text}")))
        for sentence in candidates
    ]

    similarity = [0.0] * len(candidates)
    if embeddings is not None:
        try:
            query = embeddings.embed_query(question)
            vectors = embeddings.embed_documents([sentence.text for sentence in candidates])
            similarity = [cosine(query, vector) for vector in vectors]
        except Exception:  # pragma: no cover - dépend du backend d'embeddings
            similarity = [0.0] * len(candidates)

    ranked = sorted(
        (
            (count, score, position)
            for position, (count, score) in enumerate(zip(shared, similarity))
            if (terms and count >= required) or score >= min_score
        ),
        reverse=True,
    )

    chosen: list[Sentence] = []
    seen: set[str] = set()
    for _count, _score, position in ranked:
        sentence = candidates[position]
        if sentence.text.lower() in seen:
            continue
        seen.add(sentence.text.lower())
        chosen.append(sentence)
        if len(chosen) >= max_sentences:
            break

    return "\n\n".join(f"{sentence.text} [{sentence.passage}]" for sentence in chosen)
