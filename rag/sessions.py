"""Documents des visiteurs, isolés par session (démo publique).

Rôle : sur une démo publique, un index partagé exposerait le document d'un
visiteur à tous les autres. Chaque session reçoit donc son propre dossier
de fichiers et sa propre collection Chroma, supprimés après
SESSION_TTL_MINUTES.
"""

from __future__ import annotations

import logging
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Callable

from rag.config import SESSION_TTL_MINUTES, SESSIONS_DIR

logger = logging.getLogger(__name__)

_SAFE_ID = re.compile(r"^[a-f0-9]{32}$")


def new_session_id() -> str:
    return uuid.uuid4().hex


def session_dir(session_id: str, root: Path | str | None = None) -> Path:
    """Dossier d'une session. Refuse tout identifiant qui n'est pas un UUID
    hexadécimal : l'identifiant sert à construire un chemin sur le disque."""
    if not _SAFE_ID.match(session_id or ""):
        raise ValueError("Identifiant de session invalide")
    return Path(root or SESSIONS_DIR) / session_id


def collection_name(session_id: str) -> str:
    """Nom de la collection Chroma privée d'une session."""
    session_dir(session_id)  # valide l'identifiant
    return f"session_{session_id}"


def safe_file_name(name: str) -> str:
    """Nom de fichier sans chemin : neutralise `../../etc/passwd`."""
    cleaned = Path(str(name).replace("\\", "/")).name.strip()
    return cleaned or "document"


def purge_expired(
    root: Path | str | None = None,
    ttl_minutes: int = SESSION_TTL_MINUTES,
    now: float | None = None,
    on_remove: Callable[[str], None] | None = None,
) -> int:
    """Supprime les sessions plus vieilles que la durée de vie. Renvoie leur nombre.

    `on_remove` reçoit l'identifiant de chaque session supprimée : la démo
    s'en sert pour effacer aussi sa collection dans l'index.
    """
    directory = Path(root or SESSIONS_DIR)
    if not directory.is_dir():
        return 0
    limit = (now or time.time()) - ttl_minutes * 60
    removed = 0
    for child in directory.iterdir():
        try:
            if child.is_dir() and child.stat().st_mtime < limit:
                shutil.rmtree(child, ignore_errors=True)
                removed += 1
                if on_remove is not None and _SAFE_ID.match(child.name):
                    on_remove(child.name)
        except OSError as exc:  # pragma: no cover
            logger.warning("Purge impossible pour %s : %s", child, exc)
    return removed
