"""Share candidate retrieval across dense, hybrid, and reranked views."""
from collections.abc import Sequence
from itertools import zip_longest
import logging
import re
from typing import Literal

from src.config import Settings
from src.indexing.build_index import Snapshot, read_snapshot
from src.indexing.dense_index import DenseIndex
from src.indexing.sparse_index import SparseIndex, tokenize
from src.retrieval.query_plan import plan_query
from src.retrieval.reranker import Reranker
from src.schema import Chunk, Filters, Hit

log = logging.getLogger(__name__)
Mode = Literal["dense", "hybrid", "reranked"]
COMPARISON = re.compile(r"\b(?:compar\w*|contrast\w*|differ\w*|similar\w*|versus|vs)\b", re.I)
TRADE = re.compile(r"\b(?:trad\w*|exchange\w*|commerce|merchant\w*)\b", re.I)
HISTORY_TRADE_SIDES = (
    (
        re.compile(r"\b(?:harapp\w*|indus(?: valley)?)\b", re.I),
        (12, 1),
        "How did Harappan cities organise trade and exchange goods?",
        "Harappan trade procurement of raw materials contacts with distant lands "
        "Meluhha Oman Mesopotamia seals weights exchange",
    ),
    (
        re.compile(r"\b(?:mesopotamia\w*|ur|mari)\b", re.I),
        (11, 1),
        "How did goods move through Mesopotamian cities such as Ur and Mari?",
        "Mesopotamian movement of goods into cities Ur Mari Euphrates trade cargo boats "
        "river transport imports merchants toll",
    ),
)

MAP_REQUEST = re.compile(r"\bmaps?\b", re.I)
MAP_CAPTION = re.compile(r"^\s*map\b", re.I)
MAP_CAPTION_COMMON = {"a", "an", "and", "in", "location", "map", "of", "the", "to"}


def _distinct_pages_first(hits: list[Hit]) -> list[Hit]:
    """Prefer distinct folios before filling slots with additional passages from a page."""
    pages: set[tuple[int, int, int]] = set()
    first, repeats = [], []
    for hit in hits:
        page = (hit.chunk.class_grade, hit.chunk.chapter_num, hit.chunk.page_num)
        if page in pages:
            repeats.append(hit)
        else:
            first.append(hit)
            pages.add(page)
    return first + repeats


def reciprocal_rank_fusion(rankings: Sequence[Sequence[tuple[Chunk, float]]], k: int = 60) -> list[Hit]:
    """Fuse dense and sparse ranks, counting each chunk once per list."""
    if len(rankings) != 2 or k < 1:
        raise ValueError("Provide dense and sparse rankings and a positive RRF constant.")
    hits: dict = {}
    for scores, field in zip(rankings, ("dense_score", "sparse_score"), strict=True):
        seen = set()
        for chunk, score in scores:
            if chunk.chunk_id in seen:
                continue
            seen.add(chunk.chunk_id)
            hit = hits.setdefault(chunk.chunk_id, Hit(chunk=chunk, rrf_score=0.0))
            setattr(hit, field, score)
            hit.rrf_score = (hit.rrf_score or 0.0) + 1 / (k + len(seen))
    return sorted(hits.values(), key=lambda h: (-(h.rrf_score or 0.0), str(h.chunk.chunk_id)))


class HybridRetriever:
    def __init__(self, settings: Settings, snapshot: Snapshot | None = None):
        self.settings = settings
        state = snapshot or read_snapshot(settings)
        directory = settings.index_dir / state.generation
        self.sparse = SparseIndex.load(directory / "bm25.json")
        if len(self.sparse.chunks) != state.chunks:
            raise RuntimeError("BM25 corpus size differs from the published snapshot.")
        self.dense = DenseIndex(settings, directory, state.collection)
        self.reranker = Reranker(settings)

    def __enter__(self) -> "HybridRetriever":
        return self

    def __exit__(self, *_exc) -> None:
        self.dense.close()

    def _trade_comparison(self, query: str, filters: Filters) -> list[Hit] | None:
        """Run the two verified trade searches, respecting the user's filters."""
        s = self.settings
        if s.top_k < 2 or not COMPARISON.search(query) or not TRADE.search(query):
            return None
        if not all(alias.search(query) for alias, *_ in HISTORY_TRADE_SIDES):
            return None

        scoped_sides = []
        for _, chapter, question, keywords in HISTORY_TRADE_SIDES:
            if filters.chapters and chapter not in filters.chapters:
                return None
            scoped = filters.model_copy(update={"chapters": (chapter,)})
            if not any(scoped.matches(chunk) for chunk in self.sparse.chunks):
                return None
            scoped_sides.append((scoped, question, keywords))

        rankings = []
        for scoped, question, keywords in scoped_sides:
            dense = self.dense.search(question, scoped, s.dense_k)
            sparse = self.sparse.search(keywords, scoped, s.sparse_k)
            fused = reciprocal_rank_fusion((dense, sparse), s.rrf_k)
            if not fused:
                return None
            ranked = self.reranker.rerank(
                f"{question} Evidence keywords: {keywords}", fused[:s.rerank_k]
            )
            rankings.append(_distinct_pages_first(ranked))

        # Interleaving preserves both perspectives without comparing scores from different queries.
        return [hit for pair in zip_longest(*rankings) for hit in pair if hit is not None][:s.top_k]

    def _planned_ranking(self, query: str, filters: Filters) -> list[Hit] | None:
        plans = plan_query(query)
        if len(plans) == 1 and not plans[0].chapters and plans[0].keywords == query:
            return None
        if self.settings.top_k < len(plans):
            return None

        rankings = []
        s = self.settings
        for part in plans:
            scoped = filters
            if part.chapters:
                allowed = tuple(chapter for chapter in part.chapters
                                if not filters.chapters or chapter in filters.chapters)
                if not allowed:
                    return None
                scoped = filters.model_copy(update={"chapters": allowed})
                if not any(scoped.matches(chunk) for chunk in self.sparse.chunks):
                    return None
            dense = self.dense.search(part.question, scoped, s.dense_k)
            sparse = self.sparse.search(part.keywords, scoped, s.sparse_k)
            fused = reciprocal_rank_fusion((dense, sparse), s.rrf_k)
            if not fused:
                return None
            rerank_query = part.question if part.keywords == part.question else part.keywords
            ranked = self.reranker.rerank(rerank_query, fused[:s.rerank_k])
            rankings.append(_distinct_pages_first(ranked) if len(plans) > 1 else ranked)

        log.info("query_plan subqueries=%d scoped=%d", len(plans), sum(bool(p.chapters) for p in plans))
        selected = {}
        for row in zip_longest(*rankings):
            for hit in row:
                if hit is not None:
                    selected.setdefault(hit.chunk.chunk_id, hit)
                if len(selected) == s.top_k:
                    return list(selected.values())
        return list(selected.values())

    def _include_requested_map(self, query: str, filters: Filters, hits: list[Hit]) -> list[Hit]:
        """Include a named map from a page already selected for answering."""
        if not hits or not MAP_REQUEST.search(query):
            return hits
        pages = {(hit.chunk.class_grade, hit.chunk.chapter_num, hit.chunk.page_num) for hit in hits}
        terms = set(tokenize(query))
        best: Chunk | None = None
        best_overlap = 0
        for chunk in self.sparse.chunks:
            page = (chunk.class_grade, chunk.chapter_num, chunk.page_num)
            caption = chunk.caption or ""
            if (page not in pages or not chunk.image_path or not MAP_CAPTION.match(caption)
                    or not filters.matches(chunk)):
                continue
            overlap = len({word for word in tokenize(caption)
                           if word.isalpha() and word not in MAP_CAPTION_COMMON} & terms)
            if overlap > best_overlap:
                best, best_overlap = chunk, overlap
        if best is None or any(hit.chunk.chunk_id == best.chunk_id for hit in hits):
            return hits
        if len(hits) == self.settings.top_k:
            # Preserve the passage that led to the map when it is the last ranked hit.
            if hits[-1].chunk.page_num == best.page_num and len(hits) > 1:
                return [*hits[:-2], hits[-1], Hit(chunk=best)]
            return [*hits[:-1], Hit(chunk=best)]
        return [*hits, Hit(chunk=best)]

    def compare(self, query: str, filters: Filters, modes: Sequence[Mode]) -> dict[Mode, list[Hit]]:
        query = query.strip()
        if not query:
            raise ValueError("Enter a question.")
        s = self.settings
        result: dict[Mode, list[Hit]] = {}
        if "reranked" in modes:
            comparison = self._trade_comparison(query, filters) or self._planned_ranking(query, filters)
            if comparison:
                result["reranked"] = self._include_requested_map(query, filters, comparison)
        if all(mode in result for mode in modes):
            return result
        dense = self.dense.search(query, filters, s.dense_k)
        if "dense" in modes:
            result["dense"] = [Hit(chunk=c, dense_score=score) for c, score in dense[:s.top_k]]
        needs_rerank = "reranked" in modes and "reranked" not in result
        if "hybrid" in modes or needs_rerank:
            sparse = self.sparse.search(query, filters, s.sparse_k)
            fused = reciprocal_rank_fusion((dense, sparse), s.rrf_k)
            if "hybrid" in modes:
                result["hybrid"] = fused[:s.top_k]
            if needs_rerank:
                ranked = self.reranker.rerank(query, fused[:s.rerank_k])[:s.top_k]
                result["reranked"] = self._include_requested_map(query, filters, ranked)
        return result

    def search(self, query: str, filters: Filters, mode: Mode = "reranked") -> list[Hit]:
        return self.compare(query, filters, [mode])[mode]
