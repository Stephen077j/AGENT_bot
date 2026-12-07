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
    EXTRACTIVE_FALLBACK,
    HYBRID_SEARCH,
    INSUFFICIENT_CONTEXT_TOKEN,
    NO_CONTEXT_MESSAGE,
    RELEVANCE_THRESHOLD,
    TOP_K,
)
from rag.extractive import cosine, extractive_answer
from rag.lexical import BM25
from rag.llm import get_llm, message_text
from rag.prompts import ANSWER_PROMPT, format_context
from rag.vectorstore import get_vectorstore

logger = logging.getLogger(__name__)

# Constante de la fusion par rangs réciproques (RRF) ; 60 est la valeur de
# l'article d'origine et celle que tout le monde reprend.
RRF_K = 60

# En dessous, une réponse est considérée comme vide (« [1] », « Oui. »).
MIN_ANSWER_CHARS = 8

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
    # "generated" : rédigée par le LLM ; "extractive" : phrases exactes des
    # passages (repli sans LLM) ; "none" : refus, rien de pertinent.
    mode: str = "generated"
    model: str | None = None  # modèle qui a rédigé la réponse, si connu


# --------------------------------------------------------------------------
# Fonctions pures (testables sans LLM ni base vectorielle)
# --------------------------------------------------------------------------
def filter_by_relevance(
    scored_documents: list[tuple[Document, float]],
    threshold: float = RELEVANCE_THRESHOLD,
    always_keep: frozenset[int] = frozenset(),
) -> list[SourcePassage]:
    """Écarte les passages sous le seuil et les numérote pour la citation.

    `always_keep` : positions des passages retrouvés par mots-clés (recherche
    hybride). Un passage qui contient le terme exact de la question est
    conservé même si sa similarité vectorielle est faible.
    """
    passages: list[SourcePassage] = []
    for position, (document, score) in enumerate(scored_documents):
        if score < threshold and position not in always_keep:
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


def is_hollow(text: str) -> bool:
    """Vrai si la réponse ne contient presque rien une fois les [n] retirés."""
    return len(_CITATION_RE.sub("", text or "").strip(" .:;,-\n")) < MIN_ANSWER_CHARS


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

    # Comparaison insensible à la casse : un petit modèle écrit parfois
    # « Information_ABSENTE » au lieu du jeton exact.
    if not text or INSUFFICIENT_CONTEXT_TOKEN.lower() in text.lower():
        return Answer(
            text=NO_CONTEXT_MESSAGE,
            grounded=False,
            sources=(),
            retrieved=retrieved,
            mode="none",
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
        extractive_fallback: bool = EXTRACTIVE_FALLBACK,
        hybrid: bool = HYBRID_SEARCH,
        rescue_refusals: bool = False,
    ) -> None:
        self.hybrid = hybrid
        # À activer avec un petit modèle local, dont le refus n'est pas
        # fiable. Avec un grand modèle, son refus fait foi : laisser à False.
        self.rescue_refusals = rescue_refusals
        self._lexical_cache: tuple[int, list[Document], BM25] | None = None
        self.vectorstore = vectorstore if vectorstore is not None else get_vectorstore()
        self._llm = llm
        self.top_k = top_k
        self.relevance_threshold = relevance_threshold
        self.extractive_fallback = extractive_fallback

    @property
    def llm(self):
        # Instanciation paresseuse : poser une question ne doit pas être
        # bloqué par un provider mal configuré tant qu'on n'en a pas besoin.
        if self._llm is None:
            self._llm = get_llm()
        return self._llm

    def retrieve(self, question: str) -> list[SourcePassage]:
        try:
            if self.hybrid and hasattr(self.vectorstore, "get"):
                scored, lexical = self._hybrid_search(question)
            else:
                scored = self.vectorstore.similarity_search_with_relevance_scores(
                    question, k=self.top_k
                )
                lexical = frozenset()
        except Exception as exc:
            raise PipelineError(f"Recherche impossible dans l'index : {exc}") from exc
        return filter_by_relevance(scored, self.relevance_threshold, lexical)

    # -- Recherche hybride --------------------------------------------------
    def _corpus(self) -> tuple[list[Document], BM25]:
        """Tous les chunks de la collection et leur index BM25, mis en cache.

        Le cache est invalidé quand le nombre de chunks change (nouvelle
        indexation). Convient aux collections de quelques milliers de chunks ;
        au-delà, il faudrait un index lexical persistant.
        """
        raw = self.vectorstore.get(include=["documents", "metadatas"])
        texts = raw.get("documents") or []
        if self._lexical_cache is None or self._lexical_cache[0] != len(texts):
            documents = [
                Document(page_content=text, metadata=metadata or {})
                for text, metadata in zip(texts, raw.get("metadatas") or [])
            ]
            self._lexical_cache = (len(texts), documents, BM25(texts))
        return self._lexical_cache[1], self._lexical_cache[2]

    def _hybrid_search(
        self, question: str
    ) -> tuple[list[tuple[Document, float]], frozenset[int]]:
        """Fusionne le classement vectoriel et le classement BM25 (RRF).

        Renvoie les `top_k` meilleurs passages avec leur similarité
        vectorielle, et les positions de ceux que BM25 a placés en tête.
        """
        pool = max(self.top_k * 4, 16)
        dense = self.vectorstore.similarity_search_with_relevance_scores(question, k=pool)
        corpus, bm25 = self._corpus()
        if not corpus:
            return dense[: self.top_k], frozenset()

        def key(document: Document) -> str:
            return document.metadata.get("chunk_id") or document.page_content

        lexical_scores = bm25.scores(question)
        lexical_order = sorted(
            (index for index, score in enumerate(lexical_scores) if score > 0),
            key=lambda index: lexical_scores[index],
            reverse=True,
        )[:pool]

        documents: dict[str, Document] = {}
        similarity: dict[str, float] = {}
        fused: dict[str, float] = {}
        for rank, (document, score) in enumerate(dense, start=1):
            documents[key(document)] = document
            similarity[key(document)] = score
            fused[key(document)] = fused.get(key(document), 0.0) + 1 / (RRF_K + rank)
        for rank, index in enumerate(lexical_order, start=1):
            document = corpus[index]
            documents.setdefault(key(document), document)
            fused[key(document)] = fused.get(key(document), 0.0) + 1 / (RRF_K + rank)

        best = sorted(fused, key=fused.get, reverse=True)[: self.top_k]

        # Un passage trouvé seulement par mots-clés n'a pas encore de
        # similarité vectorielle : on la calcule pour pouvoir l'afficher.
        missing = [name for name in best if name not in similarity]
        embeddings = getattr(self.vectorstore, "embeddings", None)
        if missing and embeddings is not None:
            query = embeddings.embed_query(question)
            vectors = embeddings.embed_documents([documents[name].page_content for name in missing])
            for name, vector in zip(missing, vectors):
                similarity[name] = max(0.0, min(1.0, cosine(query, vector)))

        lexical_top = {key(corpus[index]) for index in lexical_order[: self.top_k]}
        scored = [(documents[name], similarity.get(name, 0.0)) for name in best]
        kept = frozenset(
            position for position, name in enumerate(best) if name in lexical_top
        )
        return scored, kept

    def extract(self, question: str, passages: list[SourcePassage]) -> Answer:
        """Réponse sans LLM : les phrases des passages les plus proches."""
        text = extractive_answer(
            question, passages, getattr(self.vectorstore, "embeddings", None)
        )
        if not text:
            return Answer(
                text=NO_CONTEXT_MESSAGE,
                grounded=False,
                retrieved=tuple(passages),
                mode="none",
            )
        cited = parse_citations(text)
        sources = tuple(p for p in passages if p.index in cited) or tuple(passages)
        return Answer(
            text=text,
            grounded=True,
            sources=sources,
            retrieved=tuple(passages),
            mode="extractive",
        )

    def answer(self, question: str, generate: bool = True) -> Answer:
        """Répond à la question. `generate=False` force le mode extractif."""
        question = (question or "").strip()
        if not question:
            return Answer(text=NO_CONTEXT_MESSAGE, grounded=False, mode="none")

        passages = self.retrieve(question)
        if not passages:
            # Rien de pertinent : on le dit franchement, sans appeler le LLM.
            # Économise un appel API et rend le refus déterministe.
            return Answer(text=NO_CONTEXT_MESSAGE, grounded=False, mode="none")

        if not generate:
            return self.extract(question, passages)

        messages = ANSWER_PROMPT.format_messages(
            context=format_context(passages), question=question
        )
        try:
            response = self.llm.invoke(messages)
        except Exception as exc:
            if self.extractive_fallback:
                # Pas de jeton, quota épuisé, fournisseur en panne : la démo
                # continue de répondre, avec du texte exact et cité.
                logger.warning("Génération indisponible, repli extractif : %s", exc)
                return self.extract(question, passages)
            raise PipelineError(f"Le modèle de génération a échoué : {exc}") from exc

        answer = build_answer(message_text(response), passages)

        # Filet de sécurité pour les petits modèles. Une réponse réduite à
        # « [1] » n'apprend rien ; et un petit modèle renvoie parfois le jeton
        # de refus alors que l'information est dans les extraits. Dans les
        # deux cas on tente la citation directe, qui a ses propres critères
        # (mots communs avec la question) et refuse d'elle-même le hors-sujet.
        empty = answer.grounded and is_hollow(answer.text)
        if empty or (not answer.grounded and self.rescue_refusals):
            quoted = self.extract(question, passages)
            if quoted.grounded:
                return quoted
            if empty:
                return Answer(
                    text=NO_CONTEXT_MESSAGE,
                    grounded=False,
                    retrieved=tuple(passages),
                    mode="none",
                )

        model = getattr(self._llm, "last_model", None)
        if model is None:
            return answer
        return Answer(
            text=answer.text,
            grounded=answer.grounded,
            sources=answer.sources,
            retrieved=answer.retrieved,
            mode=answer.mode,
            model=model,
        )
