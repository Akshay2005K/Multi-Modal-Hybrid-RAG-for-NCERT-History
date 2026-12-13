"""Interactive comparison of textbook retrieval and cited multimodal answers."""
import logging
from threading import RLock
from time import perf_counter

import streamlit as st

from src.config import Settings
from src.generation.provider import ProviderRateLimitError
from src.generation.synthesizer import Synthesizer, evidence_image
from src.indexing.build_index import Snapshot, read_snapshot
from src.retrieval.hybrid_retriever import HybridRetriever
from src.schema import Filters, Hit, load_manifest

log = logging.getLogger(__name__)
MODES = {"Dense Only": "dense", "Hybrid + Reranker": "reranked"}


@st.cache_resource(max_entries=2)
def resources(snapshot_json: str, _settings: Settings):
    return HybridRetriever(_settings, Snapshot.model_validate_json(snapshot_json)), RLock()


def score(value: float | None) -> str:
    return "—" if value is None else f"{value:.4f}"


def show_hit(hit: Hit, settings: Settings) -> None:
    chunk = hit.chunk
    with st.expander(f"{chunk.citation}  {chunk.chapter_title}"):
        st.caption(f"{chunk.artifact_type.replace('_', ' ').title()} · "
                   f"{chunk.pdf_file}, PDF page {chunk.pdf_page}")
        st.caption(f"Dense {score(hit.dense_score)} · BM25 {score(hit.sparse_score)} · "
                   f"RRF {score(hit.rrf_score)} · Reranker {score(hit.reranker_score)}")
        if chunk.section:
            st.caption(chunk.section)
        st.text(chunk.text)
    if chunk.image_path:
        path = evidence_image(settings.image_dir, chunk.image_path)
        if path.is_file():
            st.image(str(path), caption=f"{chunk.caption or chunk.chapter_title} {chunk.citation}")
        else:
            st.caption(f"Image file unavailable for {chunk.citation}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    st.set_page_config(page_title="NCERT History Search", layout="wide")
    st.title("NCERT History Search")
    settings = Settings()
    try:
        chapters = load_manifest(settings.manifest_path)
        snapshot = read_snapshot(settings)
    except (OSError, ValueError) as exc:
        st.error(str(exc))
        return

    names = {"All": ("All", None), "Class 11 - World History": (11, "World History"),
             "Class 12 - Indian History": (12, "Indian History")}
    choice = st.sidebar.selectbox("Class Filter", list(names))
    grade, curriculum = names[choice]
    era = st.sidebar.selectbox("Era Filter", ["All", "Ancient", "Medieval", "Early Modern", "Modern"])
    labels = {(c.class_grade, c.chapter_num): f"Class {c.class_grade} · {c.chapter_num}. {c.chapter_title}"
              for c in chapters.values() if (grade == "All" or c.class_grade == grade)
              and (era == "All" or c.era == era)}
    selected = st.sidebar.multiselect("Chapter Multi-Select", list(labels), format_func=labels.__getitem__,
                                      key=f"chapters:{grade}:{era}")
    choice_mode = st.sidebar.radio("Retrieval Mode", list(MODES), index=1)
    compare = st.sidebar.checkbox("Compare side by side")
    filters = Filters(class_grade=grade, curriculum=curriculum,
                      era=None if era == "All" else era, chapters=tuple(selected))
    with st.form("question"):
        query = st.text_input("Ask a question about NCERT History", max_chars=1800)
        submitted = st.form_submit_button("Search", type="primary")
    if submitted:
        st.session_state.pop("answer", None)
        if not query.strip():
            st.warning("Enter a question.")
            return
        names_to_run = list(MODES) if compare else [choice_mode]
        try:
            with st.spinner("Retrieving NCERT evidence…"):
                retriever, lock = resources(snapshot.model_dump_json(), settings)
                with lock:
                    started = perf_counter()
                    ranked = retriever.compare(query, filters, [MODES[name] for name in names_to_run])
                log.info("retrieval modes=%s latency_ms=%.0f hits=%s", ",".join(ranked),
                         (perf_counter() - started) * 1000, [len(hits) for hits in ranked.values()])
                synth = Synthesizer(settings)
                results = []
                for name in names_to_run:
                    hits = ranked[MODES[name]]
                    try:
                        answer = synth.answer(query, hits)
                    except ProviderRateLimitError as exc:
                        answer = exc.user_message
                    except Exception as exc:
                        log.warning("Answer generation failed (%s)", type(exc).__name__)
                        answer = "Answer generation failed. The retrieved sources are available below."
                    results.append((name, answer, hits))
            st.session_state["answer"] = (snapshot.generation, query, filters, names_to_run, results)
        except Exception:
            log.exception("Search failed")
            st.error("Search failed. Check the index, model configuration and application logs.")
            return
    if "answer" in st.session_state:
        generation, question, previous_filters, previous_modes, results = st.session_state["answer"]
        if (generation, previous_filters, previous_modes) != (
                snapshot.generation, filters, list(MODES) if compare else [choice_mode]):
            st.session_state.pop("answer")
            return
        st.subheader(question)
        columns = st.columns(len(results)) if len(results) > 1 else [st.container()]
        for column, (name, answer, hits) in zip(columns, results, strict=True):
            with column:
                st.markdown(f"**{name}**")
                st.markdown(answer)
                for hit in hits:
                    show_hit(hit, settings)


if __name__ == "__main__":
    main()
