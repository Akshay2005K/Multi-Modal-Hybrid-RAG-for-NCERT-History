"""BM25 with historical term normalization and portable, pickle-free persistence."""
import json
from pathlib import Path
import re
import unicodedata

from rank_bm25 import BM25Okapi

from src.schema import Chunk, Filters

TOKEN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", re.I)
PHRASES = {
    "pax romana", "pax mongolica", "meiji restoration", "permanent settlement", "great bath",
    "silk route", "mughal empire", "roman empire", "constituent assembly", "civil disobedience",
    "three orders", "indus valley", "salt march", "ain i akbari", "sulh i kul",
}


def tokenize(text: str) -> list[str]:
    text = "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(c))
    text = re.sub(r"[\u2010\u2011\u2012\u2013\u2014\u2212]", "-", text).replace("’", "'")
    tokens = TOKEN.findall(text)
    words = " ".join(tokens).replace("-", " ")
    phrases = [phrase.replace(" ", "_") for phrase in sorted(PHRASES)
               if f" {phrase} " in f" {words} "]
    expanded = [part for token in tokens if "-" in token for part in token.split("-")]
    return tokens + expanded + phrases


class SparseIndex:
    def __init__(self, chunks: list[Chunk], tokens: list[list[str]] | None = None):
        if not chunks or len({x.chunk_id for x in chunks}) != len(chunks):
            raise ValueError("BM25 requires a nonempty corpus with unique chunk IDs.")
        self.chunks = chunks
        self.tokens = tokens if tokens is not None else [tokenize(c.keyword_text) or ["_"] for c in chunks]
        if len(self.tokens) != len(chunks) or not all(self.tokens):
            raise ValueError("Invalid BM25 corpus.")
        self.model = BM25Okapi(self.tokens)
        self.term_sets = [set(row) for row in self.tokens]

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({
            "version": 1,
            "chunks": [c.model_dump(mode="json") for c in self.chunks],
            "tokens": self.tokens,
        }, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "SparseIndex":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["version"] != 1:
            raise ValueError("Unsupported BM25 index format. Rebuild the index.")
        return cls([Chunk.model_validate(x) for x in payload["chunks"]], payload["tokens"])

    def search(self, query: str, filters: Filters, limit: int) -> list[tuple[Chunk, float]]:
        terms = list(dict.fromkeys(tokenize(query)))
        eligible = [i for i, chunk in enumerate(self.chunks)
                    if filters.matches(chunk) and self.term_sets[i].intersection(terms)]
        if not eligible:
            return []
        scores = self.model.get_batch_scores(terms, eligible)
        ranked = sorted(zip(eligible, scores), key=lambda x: (-x[1], str(self.chunks[x[0]].chunk_id)))
        return [(self.chunks[i], float(score)) for i, score in ranked[:limit]]
