"""BGE embeddings and pre-filtered cosine search in Qdrant."""
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

from src.config import Settings
from src.schema import Chunk, Filters

if TYPE_CHECKING:
    from qdrant_client.models import Filter


def qdrant_filter(filters: Filters) -> "Filter | None":
    from qdrant_client import models as m

    exact = {"curriculum": filters.curriculum, "era": filters.era,
             "chapter_num": filters.chapter_num}
    if filters.class_grade != "All":
        exact["class_grade"] = filters.class_grade
    conditions = [m.FieldCondition(key=key, match=m.MatchValue(value=value))
                  for key, value in exact.items() if value is not None]
    if filters.start_year is not None:
        conditions.append(m.FieldCondition(key="end_year", range=m.Range(gte=filters.start_year)))
    if filters.end_year is not None:
        conditions.append(m.FieldCondition(key="start_year", range=m.Range(lte=filters.end_year)))
    if filters.chapters:
        conditions.append(m.Filter(should=[
            m.Filter(must=[
                m.FieldCondition(key="class_grade", match=m.MatchValue(value=grade)),
                m.FieldCondition(key="chapter_num", match=m.MatchValue(value=chapter)),
            ]) for grade, chapter in filters.chapters
        ]))
    return m.Filter(must=conditions) if conditions else None


class DenseIndex:
    def __init__(self, settings: Settings, directory: Path, collection: str):
        from qdrant_client import QdrantClient

        self.settings, self.collection = settings, collection
        if settings.qdrant_url:
            key = settings.qdrant_api_key
            self.client = QdrantClient(url=settings.qdrant_url,
                                       api_key=key.get_secret_value() if key else None,
                                       timeout=int(settings.request_timeout))
        else:
            self.client = QdrantClient(path=str(directory / "qdrant"))

    @cached_property
    def encoder(self):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(self.settings.embedding_model, device=self.settings.device)

    def close(self) -> None:
        self.client.close()

    def build(self, chunks: list[Chunk]) -> None:
        from qdrant_client import models as m

        if not chunks:
            raise ValueError("Cannot index an empty corpus.")
        dimension = self.encoder.get_sentence_embedding_dimension()
        self.client.create_collection(self.collection,
                                      vectors_config=m.VectorParams(size=dimension, distance=m.Distance.COSINE))
        if self.settings.qdrant_url:
            for key in ("class_grade", "chapter_num", "start_year", "end_year"):
                self.client.create_payload_index(self.collection, key, m.PayloadSchemaType.INTEGER, wait=True)
            for key in ("curriculum", "era"):
                self.client.create_payload_index(self.collection, key, m.PayloadSchemaType.KEYWORD, wait=True)
        size = self.settings.batch_size
        for offset in range(0, len(chunks), size):
            batch = chunks[offset:offset + size]
            vectors = self.encoder.encode([c.search_text for c in batch], batch_size=size,
                                          normalize_embeddings=True, show_progress_bar=False)
            self.client.upsert(self.collection, wait=True, points=[
                m.PointStruct(id=str(chunk.chunk_id), vector=vector.tolist(),
                              payload=chunk.model_dump(mode="json"))
                for chunk, vector in zip(batch, vectors, strict=True)
            ])
        if self.client.count(self.collection, exact=True).count != len(chunks):
            raise RuntimeError("Qdrant vector count does not match the corpus.")

    def search(self, query: str, filters: Filters, limit: int) -> list[tuple[Chunk, float]]:
        model = self.settings.embedding_model.lower()
        prefix = "Represent this sentence for searching relevant passages: " if "bge" in model else ""
        vector = self.encoder.encode(prefix + query, normalize_embeddings=True, show_progress_bar=False)
        response = self.client.query_points(self.collection, query=vector.tolist(), with_payload=True,
                                            query_filter=qdrant_filter(filters), limit=limit)
        return [(Chunk.model_validate(p.payload), p.score) for p in response.points]
