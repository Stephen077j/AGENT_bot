"""Interface de la démo publique (DEMO_MODE=1).

Rôle : même pipeline RAG que l'application locale, avec ce qu'il faut pour
être ouvert à tous : un corpus de démonstration préchargé (le CV et les
projets de l'auteur), les documents de chaque visiteur isolés dans sa
session, une interface en français et en anglais, et un repli extractif
quand le modèle de génération n'est pas disponible.
"""

from __future__ import annotations

import re
import time

import streamlit as st

from ingest import run_ingestion
from rag.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DEMO_DATA_DIR,
    FASTEMBED_MODEL,
    HF_MODELS,
    LLM_PROVIDER,
    LOCAL_MODEL_FILE,
    MAX_GENERATIONS_PER_SESSION,
    MAX_UPLOAD_FILES,
    MAX_UPLOAD_MB,
    RELEVANCE_THRESHOLD,
    SESSION_TTL_MINUTES,
    TOP_K,
)
from rag.embeddings import get_embeddings
from rag.llm import get_llm
from rag.loaders import discover_files
from rag.pipeline import Answer, PipelineError, RagPipeline
from rag.sessions import (
    collection_name,
    new_session_id,
    purge_expired,
    safe_file_name,
    session_dir,
)
from rag.vectorstore import count_documents, delete_collection, get_vectorstore

PORTFOLIO_URL = "https://stephen077-go.vercel.app"
CODE_URL = "https://github.com/Stephen077j/AGENT_bot"

TEXT = {
    "fr": {
        "title": "Assistant RAG : interrogez le CV de Joel Stephen",
        "subtitle": (
            "Il répond uniquement à partir des documents, cite le passage exact "
            "sur lequel il s'appuie, et dit qu'il ne sait pas quand "
            "l'information n'y est pas."
        ),
        "try": "Essayez une question",
        "suggestions": [
            "Quelle est son expérience en RAG et en LLM ?",
            "Quels projets sont en production ?",
            "Est-il disponible en freelance, et où est-il basé ?",
            "Quel est son salaire actuel ?",
        ],
        "trap": "Question piège : la réponse n'est pas dans les documents.",
        "input": "Posez votre question…",
        "language": "Langue",
        "corpus": "Documents interrogés",
        "corpus_demo": "CV et projets de Joel Stephen",
        "corpus_mine": "Mes documents ({n})",
        "upload_title": "Tester avec vos documents",
        "upload_label": "PDF, TXT ou Markdown",
        "upload_button": "Indexer mes fichiers",
        "upload_note": (
            "Vos fichiers restent dans votre session, ne sont visibles par aucun "
            "autre visiteur et sont supprimés au bout de {ttl} minutes. "
            "N'envoyez pas de document confidentiel sur une démo publique."
        ),
        "upload_limit": "Maximum {files} fichiers de {mb} Mo chacun.",
        "upload_too_many": "Trop de fichiers : {files} au maximum.",
        "upload_too_big": "« {name} » dépasse {mb} Mo.",
        "upload_done": "{n} passage(s) indexé(s). Vous interrogez maintenant vos documents.",
        "upload_none": "Aucun texte lisible dans ces fichiers.",
        "upload_skipped": "Ignoré : {name}",
        "expired": "Vos documents ont expiré. Déposez-les à nouveau.",
        "indexing": "Indexation…",
        "thinking": "Recherche des passages, puis rédaction par le modèle (10 à 40 secondes)…",
        "no_answer": (
            "Je ne trouve pas cette information dans les documents. "
            "Je préfère le dire plutôt que d'inventer une réponse."
        ),
        "generated_by": "Rédigé par `{model}` à partir de {n} passage(s) · {s:.1f} s",
        "generated": "Rédigé par le modèle à partir de {n} passage(s) · {s:.1f} s",
        "extractive": (
            "Réponse par citation : voici les phrases exactes des documents "
            "qui répondent le mieux à votre question, sans reformulation."
        ),
        "extractive_meta": "Phrases extraites telles quelles de {n} passage(s) · {s:.1f} s",
        "sources": "Sources utilisées ({n})",
        "examined": "{n} passage(s) examiné(s), aucun jugé concluant",
        "score": "pertinence {score:.2f}",
        "keyword": "trouvé par mots-clés",
        "how": "Comment ça marche",
        "how_body": (
            "1. **Découpage** : chaque document est coupé en passages de "
            "{chunk} caractères (recouvrement {overlap}).\n"
            "2. **Vectorisation** : `{embed}`, exécuté sur le serveur.\n"
            "3. **Recherche hybride** : similarité cosinus dans ChromaDB et "
            "mots-clés (BM25), fusionnés ; on garde {k} passages, sans ceux "
            "sous {threshold} qui ne contiennent aucun terme de la question.\n"
            "4. **Rédaction** : le modèle ne voit que ces passages et doit "
            "citer `[n]` ; sinon il renvoie un jeton de refus.\n"
            "5. **Contrôle** : seuls les passages réellement cités sont "
            "affichés. Si aucun modèle ne répond, la démo cite les phrases "
            "exactes au lieu d'afficher une erreur."
        ),
        "models": "Modèles de rédaction essayés dans l'ordre : {models}",
        "no_token": "Aucun modèle de rédaction configuré : la démo tourne en mode extractif.",
        "local_model": (
            "Rédaction par `{model}`, un modèle de 1,5 milliard de paramètres "
            "exécuté sur le processeur de ce serveur avec llama.cpp : aucune "
            "API externe, aucune clé. Comptez quelques dizaines de secondes par réponse."
        ),
        "stack": "LangChain · ChromaDB · BM25 + embeddings · llama.cpp · Docker · 71 tests",
        "code": "Voir le code",
        "portfolio": "Portfolio de l'auteur",
        "error": "Une erreur est survenue : {error}",
        "quota": "Limite de la démo atteinte : les réponses suivantes sont extractives.",
        "warming": "Préparation de la démo : chargement des modèles et indexation des documents (jusqu'à deux minutes au premier démarrage)…",
    },
    "en": {
        "title": "RAG assistant: ask Joel Stephen's CV",
        "subtitle": (
            "It answers only from the documents, quotes the exact passage it "
            "relies on, and says it does not know when the information is not there."
        ),
        "try": "Try a question",
        "suggestions": [
            "Which projects are in production?",
            "Is he available for freelance work, and where is he based?",
            "What is ARENAH?",
            "What is his current salary?",
        ],
        "trap": "Trick question: the answer is not in the documents.",
        "input": "Ask your question…",
        "language": "Language",
        "corpus": "Documents searched",
        "corpus_demo": "Joel Stephen's CV and projects",
        "corpus_mine": "My documents ({n})",
        "upload_title": "Try it with your documents",
        "upload_label": "PDF, TXT or Markdown",
        "upload_button": "Index my files",
        "upload_note": (
            "Your files stay in your session, are not visible to any other "
            "visitor and are deleted after {ttl} minutes. Do not upload a "
            "confidential document to a public demo."
        ),
        "upload_limit": "At most {files} files of {mb} MB each.",
        "upload_too_many": "Too many files: {files} at most.",
        "upload_too_big": "“{name}” is larger than {mb} MB.",
        "upload_done": "{n} passage(s) indexed. You are now searching your documents.",
        "upload_none": "No readable text in these files.",
        "upload_skipped": "Skipped: {name}",
        "expired": "Your documents have expired. Please upload them again.",
        "indexing": "Indexing…",
        "thinking": "Searching the passages, then the model writes (10 to 40 seconds)…",
        "no_answer": (
            "I cannot find this information in the documents. "
            "I would rather say so than make up an answer."
        ),
        "generated_by": "Written by `{model}` from {n} passage(s) · {s:.1f} s",
        "generated": "Written by the model from {n} passage(s) · {s:.1f} s",
        "extractive": (
            "Answer by quotation: here are the exact sentences of the documents "
            "that best answer your question, not rephrased."
        ),
        "extractive_meta": "Sentences quoted as they are from {n} passage(s) · {s:.1f} s",
        "sources": "Sources used ({n})",
        "examined": "{n} passage(s) examined, none conclusive",
        "score": "relevance {score:.2f}",
        "keyword": "found by keywords",
        "how": "How it works",
        "how_body": (
            "1. **Chunking**: each document is cut into passages of {chunk} "
            "characters (overlap {overlap}).\n"
            "2. **Embedding**: `{embed}`, run on the server.\n"
            "3. **Hybrid retrieval**: cosine similarity in ChromaDB and keywords "
            "(BM25), fused; {k} passages are kept, without those under "
            "{threshold} that contain no term of the question.\n"
            "4. **Writing**: the model only sees these passages and must cite "
            "`[n]`; otherwise it returns a refusal token.\n"
            "5. **Check**: only the passages actually cited are shown. If no "
            "model answers, the demo quotes the exact sentences instead of "
            "showing an error."
        ),
        "models": "Writing models tried in order: {models}",
        "no_token": "No writing model configured: the demo runs in extractive mode.",
        "local_model": (
            "Written by `{model}`, a 1.5-billion-parameter model run on this "
            "server's CPU with llama.cpp: no external API, no key. Allow a "
            "few tens of seconds per answer."
        ),
        "stack": "LangChain · ChromaDB · BM25 + embeddings · llama.cpp · Docker · 71 tests",
        "code": "View the code",
        "portfolio": "Author's portfolio",
        "error": "Something went wrong: {error}",
        "quota": "Demo limit reached: the next answers are extractive.",
        "warming": "Preparing the demo: loading the models and indexing the documents (up to two minutes on first start)…",
    },
}


def purge_sessions() -> None:
    """Efface les fichiers et la collection des sessions expirées."""
    purge_expired(on_remove=lambda session_id: delete_collection(collection_name(session_id)))


# --------------------------------------------------------------------------
# Ressources partagées entre les visiteurs (lecture seule)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def shared_embeddings():
    purge_sessions()
    return get_embeddings()


@st.cache_resource(show_spinner=False)
def llm_state() -> dict:
    """Le modèle de rédaction et, s'il n'a pas pu démarrer, la raison.

    Un modèle local est chargé ici, une fois par démarrage du serveur, pour
    que le premier visiteur n'attende pas le chargement. L'erreur est gardée
    pour être affichée dans « Comment ça marche » : sur un hébergeur dont on
    ne voit pas les journaux, c'est le seul moyen de savoir pourquoi la démo
    répond par citation.
    """
    try:
        llm = get_llm()
        if hasattr(llm, "load"):
            llm.load()
        return {"llm": llm, "error": None}
    except Exception as exc:
        return {"llm": None, "error": f"{type(exc).__name__}: {exc}"[:400]}


def shared_llm():
    """Le modèle de rédaction, ou None s'il n'est pas disponible."""
    return llm_state()["llm"]


@st.cache_resource(show_spinner=False)
def demo_pipeline(lang: str) -> RagPipeline:
    """Corpus de démonstration d'une langue, indexé au premier appel."""
    store = get_vectorstore(embeddings=shared_embeddings(), collection_name=f"demo_{lang}")
    if count_documents(store) == 0:
        run_ingestion(discover_files(DEMO_DATA_DIR / lang), store=store)
    return RagPipeline(vectorstore=store, llm=shared_llm(), extractive_fallback=True, rescue_refusals=True)


# --------------------------------------------------------------------------
# Session du visiteur
# --------------------------------------------------------------------------
def detect_language() -> str:
    requested = str(st.query_params.get("lang", "")).lower()
    if requested in TEXT:
        return requested
    try:
        locale = (st.context.locale or "").lower()
    except Exception:
        locale = ""
    return "fr" if locale.startswith("fr") else "en"


def init_state() -> None:
    state = st.session_state
    state.setdefault("sid", new_session_id())
    state.setdefault("lang", detect_language())
    state.setdefault("history", [])
    state.setdefault("corpus", "demo")
    state.setdefault("my_chunks", 0)
    state.setdefault("generations", 0)
    state.setdefault("pending", None)


def session_pipeline() -> RagPipeline:
    """Index privé du visiteur (créé à la demande, gardé pour la session)."""
    state = st.session_state
    if "my_pipeline" not in state:
        # Même base que la démo, collection à part : le visiteur ne voit
        # et n'interroge que la sienne.
        store = get_vectorstore(
            embeddings=shared_embeddings(), collection_name=collection_name(state.sid)
        )
        state.my_pipeline = RagPipeline(
            vectorstore=store,
            llm=shared_llm(),
            extractive_fallback=True,
            rescue_refusals=True,
        )
    return state.my_pipeline


def forget_my_documents() -> None:
    state = st.session_state
    state.pop("my_pipeline", None)
    state.my_chunks = 0
    state.corpus = "demo"


def index_uploads(uploads, t: dict) -> None:
    if len(uploads) > MAX_UPLOAD_FILES:
        st.error(t["upload_too_many"].format(files=MAX_UPLOAD_FILES))
        return
    for uploaded in uploads:
        if uploaded.size > MAX_UPLOAD_MB * 1024 * 1024:
            st.error(t["upload_too_big"].format(name=uploaded.name, mb=MAX_UPLOAD_MB))
            return

    purge_sessions()
    folder = session_dir(st.session_state.sid) / "files"
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for uploaded in uploads:
        destination = folder / safe_file_name(uploaded.name)
        destination.write_bytes(uploaded.getbuffer())
        paths.append(destination)

    with st.spinner(t["indexing"]):
        pipeline = session_pipeline()
        result = run_ingestion(paths, store=pipeline.vectorstore)

    for failure in result.failures:
        st.warning(t["upload_skipped"].format(name=failure))
    if result.total_in_index == 0:
        st.warning(t["upload_none"])
        return
    st.session_state.my_chunks = result.total_in_index
    st.session_state.corpus = "mine"
    st.session_state.history = []
    # Relance : le choix « Mes documents » doit apparaître tout de suite. Le
    # message est gardé en session pour être affiché après la relance.
    st.session_state.flash = t["upload_done"].format(n=result.chunks_added)
    st.rerun()


# --------------------------------------------------------------------------
# Affichage
# --------------------------------------------------------------------------
_HEADING = re.compile(r"^\s*#{1,6}\s+(.*)$", re.MULTILINE)


def as_quote(text: str, limit: int = 1200) -> str:
    """Passage source en citation Markdown, sans titres géants : un `## Titre`
    du document d'origine devient une ligne en gras."""
    flattened = _HEADING.sub(r"**\1**", text.strip()[:limit])
    return "> " + flattened.replace("\n", "\n> ")


def relevance_label(passage, t: dict) -> str:
    """Sous le seuil, le passage n'a été gardé que parce qu'il contient un
    terme exact de la question : on le dit, plutôt qu'un score trompeur."""
    if passage.score < RELEVANCE_THRESHOLD:
        return t["keyword"]
    return t["score"].format(score=passage.score)


def render_sources(answer: Answer, t: dict) -> None:
    if not answer.sources:
        if answer.retrieved:
            with st.expander(t["examined"].format(n=len(answer.retrieved))):
                for passage in answer.retrieved:
                    st.caption(f"{passage.origin} · {relevance_label(passage, t)}")
                    st.text(passage.text[:500])
        return

    with st.expander(t["sources"].format(n=len(answer.sources)), expanded=True):
        for passage in answer.sources:
            st.markdown(
                f"**[{passage.index}] {passage.origin}** · "
                f"{relevance_label(passage, t)}"
            )
            st.markdown(as_quote(passage.text))


def render_answer(entry: dict, t: dict) -> None:
    answer: Answer = entry["answer"]
    seconds = entry.get("seconds", 0.0)
    count = len(answer.sources)

    if not answer.grounded:
        st.info(t["no_answer"])
    elif answer.mode == "extractive":
        st.info(t["extractive"])
        st.markdown(answer.text)
        st.caption(t["extractive_meta"].format(n=count, s=seconds))
    else:
        st.markdown(answer.text)
        if answer.model:
            st.caption(t["generated_by"].format(model=answer.model, n=count, s=seconds))
        else:
            st.caption(t["generated"].format(n=count, s=seconds))
    render_sources(answer, t)


def ask(question: str, t: dict) -> None:
    state = st.session_state
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        try:
            pipeline = session_pipeline() if state.corpus == "mine" else demo_pipeline(state.lang)
            can_generate = state.generations < MAX_GENERATIONS_PER_SESSION
            started = time.perf_counter()
            with st.spinner(t["thinking"]):
                answer = pipeline.answer(question, generate=can_generate)
            seconds = time.perf_counter() - started
        except PipelineError as exc:
            if state.corpus == "mine" and not session_dir(state.sid).exists():
                forget_my_documents()
                st.warning(t["expired"])
            else:
                st.error(t["error"].format(error=exc))
            return
        except Exception as exc:
            st.error(t["error"].format(error=exc))
            return

        if answer.mode == "generated" and answer.grounded:
            state.generations += 1
        entry = {"question": question, "answer": answer, "seconds": seconds}
        render_answer(entry, t)
        if not can_generate:
            st.caption(t["quota"])
        state.history.append(entry)


def render_sidebar(t: dict) -> None:
    state = st.session_state
    with st.sidebar:
        labels = {"fr": "Français", "en": "English"}
        chosen = st.radio(
            t["language"],
            options=list(labels),
            format_func=labels.get,
            index=list(labels).index(state.lang),
            horizontal=True,
        )
        if chosen != state.lang:
            state.lang = chosen
            if state.corpus == "demo":
                state.history = []
            st.rerun()

        if state.my_chunks:
            options = ["demo", "mine"]
            names = {
                "demo": t["corpus_demo"],
                "mine": t["corpus_mine"].format(n=state.my_chunks),
            }
            corpus = st.radio(
                t["corpus"],
                options=options,
                format_func=names.get,
                index=options.index(state.corpus),
            )
            if corpus != state.corpus:
                state.corpus = corpus
                state.history = []
                st.rerun()

        st.divider()
        st.subheader(t["upload_title"])
        uploads = st.file_uploader(
            t["upload_label"],
            type=["pdf", "txt", "md", "markdown"],
            accept_multiple_files=True,
            help=t["upload_limit"].format(files=MAX_UPLOAD_FILES, mb=MAX_UPLOAD_MB),
        )
        if uploads and st.button(t["upload_button"], type="primary"):
            index_uploads(uploads, t)
        flash = state.pop("flash", None)
        if flash:
            st.success(flash)
        st.caption(t["upload_note"].format(ttl=SESSION_TTL_MINUTES))

        st.divider()
        with st.expander(t["how"]):
            st.markdown(
                t["how_body"].format(
                    chunk=CHUNK_SIZE,
                    overlap=CHUNK_OVERLAP,
                    embed=FASTEMBED_MODEL.split("/")[-1],
                    k=TOP_K,
                    threshold=RELEVANCE_THRESHOLD,
                )
            )
            if shared_llm() is None:
                st.caption(t["no_token"])
                if llm_state()["error"]:
                    st.code(llm_state()["error"], language=None)
            elif LLM_PROVIDER == "llamacpp":
                st.caption(t["local_model"].format(model=LOCAL_MODEL_FILE.rsplit(".", 1)[0]))
            else:
                models = ", ".join(f"`{name.split('/')[-1]}`" for name in HF_MODELS)
                st.caption(t["models"].format(models=models))
        st.caption(t["stack"])

        st.link_button(t["code"], CODE_URL)
        st.link_button(t["portfolio"], PORTFOLIO_URL)


def render() -> None:
    init_state()
    state = st.session_state
    t = TEXT[state.lang]

    # Les modèles et l'index sont préparés à l'ouverture de la page, une fois
    # par démarrage du serveur : la première question n'attend pas.
    with st.spinner(t["warming"]):
        demo_pipeline(state.lang)

    render_sidebar(t)
    t = TEXT[state.lang]

    st.title(t["title"])
    st.caption(t["subtitle"])

    if state.corpus == "demo" and not state.history:
        st.markdown(f"**{t['try']}**")
        columns = st.columns(2)
        for position, suggestion in enumerate(t["suggestions"]):
            is_trap = position == len(t["suggestions"]) - 1
            if columns[position % 2].button(
                suggestion,
                key=f"suggestion-{state.lang}-{position}",
                help=t["trap"] if is_trap else None,
                use_container_width=True,
            ):
                state.pending = suggestion

    for entry in state.history:
        with st.chat_message("user"):
            st.write(entry["question"])
        with st.chat_message("assistant"):
            render_answer(entry, t)

    typed = st.chat_input(t["input"])
    question = typed or state.pending
    state.pending = None
    if question:
        ask(question, t)
