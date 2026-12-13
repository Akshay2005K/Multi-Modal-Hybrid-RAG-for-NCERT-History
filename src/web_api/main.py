"""Serve search, source metadata and indexed figures to the local frontend."""
from contextlib import asynccontextmanager
import logging
from threading import RLock
from time import perf_counter
from typing import Literal
from uuid import UUID

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from src.config import Settings
from src.generation.provider import ProviderRateLimitError
from src.generation.synthesizer import ABSTAIN, Synthesizer, evidence_image
from src.indexing.build_index import read_snapshot
from src.retrieval.hybrid_retriever import HybridRetriever
from src.schema import Chapter, Filters, Hit, load_manifest

log = logging.getLogger(__name__)
SearchMode = Literal["dense", "reranked", "compare"]
AnswerStatus = Literal["answered", "abstained", "retrieval_only", "rate_limited", "error"]


class SearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1800)
    mode: SearchMode = "reranked"
    filters: Filters = Field(default_factory=Filters)

    @field_validator("question", mode="before")
    @classmethod
    def trim_question(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value


class Source(BaseModel):
    id: UUID
    citation: str
    chapter_title: str
    section: str
    kind: str
    text: str
    caption: str | None
    figure_url: str | None
    bm25_score: float | None
    dense_score: float | None
    reranker_score: float | None

    @classmethod
    def from_hit(cls, hit: Hit) -> "Source":
        chunk = hit.chunk
        return cls(id=chunk.chunk_id, citation=chunk.citation, chapter_title=chunk.chapter_title,
                   section=chunk.section, kind=chunk.artifact_type, text=chunk.text, caption=chunk.caption,
                   figure_url=f"/api/figures/{chunk.chunk_id}" if chunk.image_path else None,
                   bm25_score=hit.sparse_score, dense_score=hit.dense_score, reranker_score=hit.reranker_score)


class SearchResult(BaseModel):
    mode: Literal["dense", "reranked"]
    answer: str
    status: AnswerStatus
    sources: list[Source]


class SearchResponse(BaseModel):
    question: str
    retrieval_ms: int
    results: list[SearchResult]


class Catalog(BaseModel):
    chapters: list[Chapter]


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        snapshot = read_snapshot(cfg)
        manifest = load_manifest(cfg.manifest_path)
        with HybridRetriever(cfg, snapshot) as retriever:
            app.state.retriever = retriever
            app.state.chapters = sorted(manifest.values(), key=lambda c: (c.class_grade, c.chapter_num))
            app.state.figures = {c.chunk_id: c.image_path for c in retriever.sparse.chunks if c.image_path}
            app.state.lock = RLock()
            yield

    app = FastAPI(title="NCERT History Search", lifespan=lifespan)

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ready"}

    @app.get("/api/catalog", response_model=Catalog)
    def catalog(request: Request) -> Catalog:
        return Catalog(chapters=request.app.state.chapters)

    @app.get("/api/figures/{figure_id}", response_class=FileResponse)
    def figure(figure_id: UUID, request: Request) -> FileResponse:
        relative = request.app.state.figures.get(figure_id)
        if not relative:
            raise HTTPException(404, "Figure unavailable.")
        try:
            path = evidence_image(cfg.image_dir, relative)
        except (OSError, ValueError):
            raise HTTPException(404, "Figure unavailable.") from None
        if not path.is_file():
            raise HTTPException(404, "Figure unavailable.")
        return FileResponse(path, media_type="image/png")

    @app.post("/api/search", response_model=SearchResponse)
    def search(payload: SearchRequest, request: Request) -> SearchResponse:
        modes = ["dense", "reranked"] if payload.mode == "compare" else [payload.mode]
        with request.app.state.lock:
            started = perf_counter()
            try:
                ranked = request.app.state.retriever.compare(payload.question, payload.filters, modes)
            except Exception as exc:
                log.warning("Retrieval failed (%s)", type(exc).__name__)
                raise HTTPException(503, "Search is temporarily unavailable. Check the API terminal.") from None
            retrieval_ms = round((perf_counter() - started) * 1000)
        log.info("retrieval modes=%s latency_ms=%d", ",".join(modes), retrieval_ms)
        results = []
        for mode in modes:
            hits = ranked[mode]
            status: AnswerStatus
            if not hits:
                status, answer = "abstained", ABSTAIN
            elif cfg.answer_provider == "none":
                status, answer = "retrieval_only", "Answer generation is disabled. Explore the retrieved sources below."
            else:
                try:
                    answer = Synthesizer(cfg).answer(payload.question, hits)
                    status = "abstained" if answer == ABSTAIN else "answered"
                except ProviderRateLimitError as exc:
                    status, answer = "rate_limited", exc.user_message
                except Exception as exc:
                    log.warning("Answer generation failed (%s)", type(exc).__name__)
                    status, answer = "error", "Answer generation failed. The retrieved sources are available below."
            results.append(SearchResult(mode=mode, status=status, answer=answer,
                                        sources=[Source.from_hit(hit) for hit in hits]))
        return SearchResponse(question=payload.question, retrieval_ms=retrieval_ms, results=results)

    return app


app = create_app()
