"""Cross-encoder relevance scoring."""
from functools import cached_property

from src.config import Settings
from src.schema import Hit


class Reranker:
    def __init__(self, settings: Settings):
        self.settings = settings

    @cached_property
    def model(self):
        from sentence_transformers import CrossEncoder

        return CrossEncoder(self.settings.reranker_model, device=self.settings.device, max_length=512)

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        if not hits:
            return []
        scores = self.model.predict([(query, hit.chunk.search_text) for hit in hits],
                                    batch_size=self.settings.batch_size, show_progress_bar=False)
        scored = [hit.model_copy(update={"reranker_score": float(score)})
                  for hit, score in zip(hits, scores, strict=True)]
        return sorted(scored, key=lambda hit: -(hit.reranker_score or 0.0))
