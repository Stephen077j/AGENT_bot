"""CLI d'ingestion : dossier /data -> chunks -> embeddings -> ChromaDB.

Rôle : script exécutable (`python ingest.py`) qui pilote le pipeline
d'indexation et affiche un rapport lisible (fichiers indexés, chunks créés,
fichiers en échec avec la raison).

Exemples :
    python ingest.py                      # indexe tout /data
    python ingest.py --reset              # vide l'index puis réindexe
    python ingest.py --path docs/note.md  # un ou plusieurs fichiers précis
    python ingest.py --chunk-size 1500 --chunk-overlap 200
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

from rag.chunking import split_documents
from rag.config import CHUNK_OVERLAP, CHUNK_SIZE, DATA_DIR
from rag.loaders import LoadFailure, discover_files, load_paths
from rag.vectorstore import add_documents, count_documents, get_vectorstore, reset_collection


@dataclass
class IngestionResult:
    indexed_files: list[str] = field(default_factory=list)
    chunks_added: int = 0
    failures: list[LoadFailure] = field(default_factory=list)
    total_in_index: int = 0


def run_ingestion(
    paths: list[Path] | None = None,
    reset: bool = False,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    store=None,
) -> IngestionResult:
    """Charge, découpe et indexe. Les fichiers illisibles sont rapportés.

    `store` permet d'indexer dans une collection précise (démo : une
    collection par visiteur). Par défaut : la collection configurée.
    """
    files = list(paths) if paths else discover_files(DATA_DIR)

    if store is None:
        if reset:
            reset_collection()
        store = get_vectorstore()

    if not files:
        return IngestionResult(total_in_index=count_documents(store))

    report = load_paths(files)
    chunks = split_documents(report.documents, chunk_size, chunk_overlap)
    added = add_documents(store, chunks)

    return IngestionResult(
        indexed_files=report.loaded_files,
        chunks_added=added,
        failures=report.failures,
        total_in_index=count_documents(store),
    )


def _print_result(result: IngestionResult) -> None:
    print(f"Fichiers indexés  : {len(result.indexed_files)}")
    for name in result.indexed_files:
        print(f"  - {name}")
    print(f"Chunks ajoutés    : {result.chunks_added}")
    print(f"Total dans l'index: {result.total_in_index}")

    if result.failures:
        print(f"\nFichiers ignorés  : {len(result.failures)}")
        for failure in result.failures:
            print(f"  ! {failure}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Indexe des documents dans ChromaDB.")
    parser.add_argument(
        "--path",
        action="append",
        dest="paths",
        help="Fichier précis à indexer (répétable). Par défaut : tout /data.",
    )
    parser.add_argument("--reset", action="store_true", help="Vide l'index avant d'indexer.")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=CHUNK_OVERLAP)
    args = parser.parse_args(argv)

    paths = [Path(p) for p in args.paths] if args.paths else None

    if paths is None and not DATA_DIR.is_dir():
        print(f"Dossier introuvable : {DATA_DIR}", file=sys.stderr)
        return 1

    try:
        result = run_ingestion(paths, args.reset, args.chunk_size, args.chunk_overlap)
    except ValueError as exc:  # paramètres de chunking incohérents
        print(f"Configuration invalide : {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Échec de l'indexation : {exc}", file=sys.stderr)
        return 2

    if not result.indexed_files and not result.failures:
        print(f"Aucun document trouvé dans {DATA_DIR}. Déposez-y des PDF/.txt/.md.")
        return 0

    _print_result(result)
    # Code de sortie non nul si tout a échoué : utile en CI / script.
    return 0 if result.indexed_files else 3


if __name__ == "__main__":
    raise SystemExit(main())
