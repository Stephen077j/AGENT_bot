"""Orchestration retrieval + génération.

Rôle : le cœur du RAG. Récupère les passages, filtre par score de
pertinence, court-circuite le LLM si rien n'est pertinent, construit le
prompt, puis renvoie un objet Answer (texte + passages sources exacts +
indicateur `grounded`). Aucune dépendance à l'UI.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from langchain_core.documents import Document

from rag.config import (
    INSUFFICIENT_CONTEXT_TOKEN,
    NO_CONTEXT_MESSAGE,
    RELEVANCE_THRESHOLD,
    TOP_K,
)
from rag.llm import get_llm, message_text
from rag.prompts import ANSWER_PROMPT, format_context
from rag.vectorstore import get_vectorstore

logger = logging.getLogger(__name__)

# Capture [1], [2][3] et [1, 2] indifféremment.
_CITATION_RE = re.compile(r"\[([\d\s,]+)\]")


class PipelineError(RuntimeError):
    """Erreur remontée à l'UI avec un message lisible (LLM injoignable, etc.)."""


@dataclass(frozen=True)
class SourcePassage:
    """Un passage retrouvé dans l'index, tel qu'il sera cité à l'utilisateur."""

    index: int  # numéro de citation [n], 1-based
    text: str  # texte EXACT du chunk, non reformulé
    source: str  # chemin complet du fichier
    file_name: str
    score: float  # pertinence 0..1 (~ similarité cosinus)
    page: int | None = None

    @classmethod
    def from_document(cls, document: Document, score: float, index: int) -> "SourcePassage":
        metadata = document.metadata or {}
        return cls(
            index=index,
            text=document.page_content,
            source=metadata.get("source", "inconnu"),
            file_name=metadata.get("file_name", "inconnu"),
            page=metadata.get("page"),
            score=round(float(score), 4),
        )

    @property
    def origin(self) -> str:
        return f"{self.file_name}, page {self.page}" if self.page else self.file_name


@dataclass(frozen=True)
class Answer:
    """Réponse complète : jamais du texte seul, toujours ses sources."""

    text: str
    grounded: bool  # False => aucune information pertinente trouvée
    sources: tuple[SourcePassage, ...] = field(default_factory=tuple)  # passages cités
    retrieved: tuple[SourcePassage, ...] = field(default_factory=tuple)  # tous les candidats


# --------------------------------------------------------------------------
# Fonctions pures (testables sans LLM ni base vectorielle)
# --------------------------------------------------------------------------
def filter_by_relevance(
    scored_documents: list[tuple[Document, float]],
    threshold: float = RELEVANCE_THRESHOLD,
) -> list[SourcePassage]:
    """Écarte les passages sous le seuil et les numérote pour la citation."""
    passages: list[SourcePassage] = []
    for document, score in scored_documents:
        if score < threshold:
            continue
        passages.append(SourcePassage.from_document(document, score, len(passages) + 1))
    return passages


def parse_citations(text: str) -> set[int]:
    """Extrait les numéros [n] réellement cités dans la réponse."""
    numbers: set[int] = set()
    for group in _CITATION_RE.findall(text):
        for token in group.split(","):
            token = token.strip()
            if token.isdigit():
                numbers.add(int(token))
    return numbers


def build_answer(raw_text: str, passages: list[SourcePassage]) -> Answer:
    """Transforme la sortie brute du LLM en Answer contrôlée.

    Deux garde-fous :
    - sentinelle détectée (ou réponse vide) => réponse « je ne sais pas »,
      sans sources, `grounded=False` ;
    - sinon, on n'expose que les passages effectivement cités (repli sur
      l'ensemble des passages si le modèle a oublié de citer).
    """
    text = (raw_text or "").strip()
    retrieved = tuple(passages)

    if not text or INSUFFICIENT_CONTEXT_TOKEN in text:
        return Answer(
            text=NO_CONTEXT_MESSAGE, grounded=False, sources=(), retrieved=retrieved
        )

    cited = parse_citations(text)
    sources = tuple(p for p in passages if p.index in cited) or retrieved
    return Answer(text=text, grounded=True, sources=sources, retrieved=retrieved)


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------
class RagPipeline:
    """Assemble vector store + LLM. Les dépendances sont injectables (tests)."""

    def __init__(
        self,
        vectorstore=None,
        llm=None,
        top_k: int = TOP_K,
        relevance_threshold: float = RELEVANCE_THRESHOLD,
    ) -> None:
        self.vectorstore = vectorstore if vectorstore is not None else get_vectorstore()
        self._llm = llm
        self.top_k = top_k
        self.relevance_threshold = relevance_threshold

    @property
    def llm(self):
        # Instanciation paresseuse : poser une question ne doit pas être
        # bloqué par un provider mal configuré tant qu'on n'en a pas besoin.
        if self._llm is None:
            self._llm = get_llm()
        return self._llm

    def retrieve(self, question: str) -> list[SourcePassage]:
        try:
            scored = self.vectorstore.similarity_search_with_relevance_scores(
                question, k=self.top_k
            )
        except Exception as exc:
            raise PipelineError(f"Recherche impossible dans l'index : {exc}") from exc
        return filter_by_relevance(scored, self.relevance_threshold)

    def answer(self, question: str) -> Answer:
        question = (question or "").strip()
        if not question:
            return Answer(text=NO_CONTEXT_MESSAGE, grounded=False)

        passages = self.retrieve(question)
        if not passages:
            # Rien de pertinent : on le dit franchement, sans appeler le LLM.
            # Économise un appel API et rend le refus déterministe.
            return Answer(text=NO_CONTEXT_MESSAGE, grounded=False)

        messages = ANSWER_PROMPT.format_messages(
            context=format_context(passages), question=question
        )
        try:
            response = self.llm.invoke(messages)
        except Exception as exc:
            raise PipelineError(f"Le modèle de génération a échoué : {exc}") from exc

        return build_answer(message_text(response), passages)
