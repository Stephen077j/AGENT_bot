"""Chargement des fichiers bruts (PDF / .txt / .md) en Documents LangChain.

Rôle : isoler l'accès disque et la lecture des formats. Chaque fichier est
lu dans son propre try/except : un PDF corrompu, chiffré ou scanné produit
une erreur *rapportée* mais n'interrompt jamais l'ingestion des autres.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader

from rag.config import SUPPORTED_EXTENSIONS

logger = logging.getLogger(__name__)

# Essayés dans l'ordre : la plupart des fichiers Windows non-UTF8 tombent en
# latin-1, qui ne lève jamais d'erreur de décodage (dernier recours).
TEXT_ENCODINGS = ("utf-8", "utf-8-sig", "cp1252", "latin-1")


class DocumentLoadError(Exception):
    """Un fichier n'a pas pu être lu (corrompu, chiffré, vide, illisible)."""


@dataclass(frozen=True)
class LoadFailure:
    path: Path
    reason: str

    def __str__(self) -> str:  # pragma: no cover - confort d'affichage
        return f"{self.path.name} : {self.reason}"


@dataclass
class LoadReport:
    """Résultat d'un chargement : ce qui a marché ET ce qui a échoué."""

    documents: list[Document] = field(default_factory=list)
    failures: list[LoadFailure] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failures

    @property
    def loaded_files(self) -> list[str]:
        seen: list[str] = []
        for doc in self.documents:
            name = doc.metadata.get("file_name", "?")
            if name not in seen:
                seen.append(name)
        return seen


def discover_files(directory: Path | str) -> list[Path]:
    """Liste récursivement les fichiers d'extension supportée."""
    directory = Path(directory)
    if not directory.is_dir():
        return []
    return sorted(
        p
        for p in directory.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def _base_metadata(path: Path) -> dict:
    # ChromaDB refuse les valeurs None dans les métadonnées : on n'ajoute
    # une clé que si elle a une valeur réelle (cf. `page` plus bas).
    return {"source": str(path), "file_name": path.name}


def load_pdf(path: Path) -> list[Document]:
    """Un Document par page non vide. Lève DocumentLoadError si inexploitable."""
    try:
        reader = PdfReader(str(path))
    except Exception as exc:  # pypdf lève des types variés selon la corruption
        raise DocumentLoadError(f"PDF illisible ou corrompu ({exc})") from exc

    if reader.is_encrypted:
        try:
            # Beaucoup de PDF "protégés" s'ouvrent avec un mot de passe vide.
            unlocked = reader.decrypt("")
        except Exception:
            unlocked = 0
        if not unlocked:
            raise DocumentLoadError("PDF protégé par mot de passe")

    documents: list[Document] = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as exc:
            # Une page cassée ne doit pas condamner tout le document.
            logger.warning("%s p.%s illisible : %s", path.name, page_number, exc)
            continue
        text = text.strip()
        if not text:
            continue
        documents.append(
            Document(
                page_content=text,
                metadata={**_base_metadata(path), "page": page_number},
            )
        )

    if not documents:
        raise DocumentLoadError(
            "aucun texte extractible (PDF scanné ou vide) — une OCR serait nécessaire"
        )
    return documents


def load_text(path: Path) -> list[Document]:
    """Charge un .txt / .md en un seul Document (le découpage vient après)."""
    raw: str | None = None
    for encoding in TEXT_ENCODINGS:
        try:
            raw = path.read_text(encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
        except OSError as exc:
            raise DocumentLoadError(f"fichier inaccessible ({exc})") from exc

    if raw is None:
        raise DocumentLoadError("encodage de caractères non reconnu")
    if not raw.strip():
        raise DocumentLoadError("fichier vide")

    return [Document(page_content=raw, metadata=_base_metadata(path))]


def load_file(path: Path) -> list[Document]:
    """Dispatch par extension."""
    path = Path(path)
    if not path.is_file():
        raise DocumentLoadError("fichier introuvable")
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return load_pdf(path)
    if suffix in {".txt", ".md", ".markdown"}:
        return load_text(path)
    raise DocumentLoadError(f"extension non supportée ({suffix or 'aucune'})")


def load_paths(paths: list[Path] | list[str]) -> LoadReport:
    """Charge une liste de fichiers en isolant chaque échec."""
    report = LoadReport()
    for raw_path in paths:
        path = Path(raw_path)
        try:
            report.documents.extend(load_file(path))
        except DocumentLoadError as exc:
            report.failures.append(LoadFailure(path, str(exc)))
        except Exception as exc:  # filet de sécurité : jamais de crash global
            logger.exception("Erreur inattendue sur %s", path)
            report.failures.append(LoadFailure(path, f"erreur inattendue ({exc})"))
    return report


def load_directory(directory: Path | str) -> LoadReport:
    return load_paths(discover_files(directory))
