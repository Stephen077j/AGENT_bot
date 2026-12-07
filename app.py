"""Interface Streamlit.

Rôle : upload de documents OU questions sur l'index existant, affichage de
la réponse ET des passages sources exacts (fichier, page, score). Cette
couche ne contient aucune logique RAG : elle appelle rag.pipeline.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from ingest import run_ingestion
from rag.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DATA_DIR,
    DEMO_MODE,
    EMBEDDING_PROVIDER,
    LLM_PROVIDER,
    RELEVANCE_THRESHOLD,
    TOP_K,
)
from rag.pipeline import Answer, PipelineError, RagPipeline
from rag.vectorstore import count_documents, get_vectorstore, reset_collection

st.set_page_config(page_title="Chatbot RAG", page_icon="📚", layout="wide")

# Démo publique hébergée : interface dédiée, index du visiteur
# isolé par session. Le reste de ce fichier est l'application locale.
if DEMO_MODE:
    import demo_app

    demo_app.render()
    st.stop()


# --------------------------------------------------------------------------
# Ressources partagées (coûteuses : chargement du modèle d'embeddings)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Chargement du modèle d'embeddings…")
def load_pipeline() -> RagPipeline:
    return RagPipeline()


def refresh_resources() -> None:
    """À appeler après toute modification de l'index."""
    st.cache_resource.clear()


def save_uploads(uploaded_files) -> list[Path]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for uploaded in uploaded_files:
        # Path().name neutralise toute tentative de traversée de répertoire
        # via un nom de fichier du type "../../etc/passwd".
        destination = DATA_DIR / Path(uploaded.name).name
        destination.write_bytes(uploaded.getbuffer())
        saved.append(destination)
    return saved


def render_sources(answer: Answer) -> None:
    """Affiche les passages sources — texte exact, jamais reformulé."""
    if not answer.sources:
        if answer.retrieved:
            with st.expander(
                f"🔎 {len(answer.retrieved)} passage(s) examiné(s), aucun jugé concluant"
            ):
                for passage in answer.retrieved:
                    st.caption(f"{passage.origin} — score {passage.score}")
                    st.text(passage.text[:500])
        return

    with st.expander(f"📄 Sources utilisées ({len(answer.sources)})", expanded=True):
        for passage in answer.sources:
            st.markdown(f"**[{passage.index}] {passage.origin}** · score {passage.score}")
            st.markdown(
                f"> {passage.text.strip()[:1200].replace(chr(10), chr(10) + '> ')}"
            )
            st.divider()


# --------------------------------------------------------------------------
# Barre latérale : état de l'index et ingestion
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("📚 Index")

    try:
        store = load_pipeline().vectorstore
        indexed = count_documents(store)
        index_error = None
    except Exception as exc:
        indexed = 0
        index_error = str(exc)

    if index_error:
        st.error(f"Index indisponible : {index_error}")
    else:
        st.metric("Chunks indexés", indexed)

    st.divider()
    st.subheader("Ajouter des documents")
    uploads = st.file_uploader(
        "PDF, TXT ou Markdown",
        type=["pdf", "txt", "md", "markdown"],
        accept_multiple_files=True,
    )
    if uploads and st.button("Indexer les fichiers déposés", type="primary"):
        with st.spinner("Indexation…"):
            paths = save_uploads(uploads)
            result = run_ingestion(paths)
        refresh_resources()
        st.success(f"{result.chunks_added} chunk(s) ajouté(s).")
        for failure in result.failures:
            st.warning(f"Ignoré — {failure}")

    if st.button(f"Réindexer tout le dossier /{DATA_DIR.name}"):
        with st.spinner("Réindexation…"):
            result = run_ingestion(reset=True)
        refresh_resources()
        st.success(f"{len(result.indexed_files)} fichier(s), {result.chunks_added} chunk(s).")
        for failure in result.failures:
            st.warning(f"Ignoré — {failure}")

    if st.button("Vider l'index"):
        reset_collection()
        refresh_resources()
        st.session_state.history = []
        st.success("Index vidé.")

    st.divider()
    st.subheader("Configuration")
    st.caption(
        f"LLM : `{LLM_PROVIDER}`  \n"
        f"Embeddings : `{EMBEDDING_PROVIDER}`  \n"
        f"Chunk : {CHUNK_SIZE} car. / overlap {CHUNK_OVERLAP}  \n"
        f"top_k : {TOP_K} · seuil : {RELEVANCE_THRESHOLD}  \n"
        "_(réglable dans `.env`)_"
    )


# --------------------------------------------------------------------------
# Zone principale : conversation
# --------------------------------------------------------------------------
st.title("📚 Chatbot RAG")
st.caption("Répond uniquement à partir de vos documents, sources à l'appui.")

if "history" not in st.session_state:
    st.session_state.history = []

for entry in st.session_state.history:
    with st.chat_message("user"):
        st.write(entry["question"])
    with st.chat_message("assistant"):
        answer: Answer = entry["answer"]
        if answer.grounded:
            st.write(answer.text)
        else:
            st.info(answer.text)
        render_sources(answer)

question = st.chat_input("Posez une question sur vos documents…")

if question:
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        if indexed == 0 and not index_error:
            st.info(
                "L'index est vide. Déposez des documents dans la barre latérale, "
                "ou lancez `python ingest.py`."
            )
        else:
            try:
                with st.spinner("Recherche et rédaction…"):
                    answer = load_pipeline().answer(question)
            except PipelineError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Erreur inattendue : {exc}")
            else:
                if answer.grounded:
                    st.write(answer.text)
                else:
                    st.info(answer.text)
                render_sources(answer)
                st.session_state.history.append(
                    {"question": question, "answer": answer}
                )
