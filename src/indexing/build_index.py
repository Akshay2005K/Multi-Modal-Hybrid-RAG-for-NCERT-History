"""Build both indexes as a versioned snapshot and publish them together."""
import argparse
from collections import Counter
from importlib.util import find_spec
import json
import logging
from pathlib import Path
from uuid import uuid4

from filelock import FileLock
from pydantic import BaseModel, Field

from src.config import Settings
from src.indexing.dense_index import DenseIndex
from src.indexing.sparse_index import SparseIndex
from src.ingestion.chunker import chunk_blocks
from src.ingestion.corpus import chapter_inputs
from src.ingestion.parser import PDFParser
from src.ingestion.vlm_captioner import Captioner
from src.schema import Chunk, load_manifest

log = logging.getLogger(__name__)


class Snapshot(BaseModel):
    generation: str = Field(pattern=r"^[a-f0-9]{32}$")
    collection: str
    embedding_model: str
    qdrant_url: str | None
    chunks: int = Field(gt=0)


def read_snapshot(settings: Settings) -> Snapshot:
    path = settings.index_dir / "active.json"
    if not path.exists():
        raise FileNotFoundError("No active index. Run python -m src.indexing.build_index.")
    snapshot = Snapshot.model_validate_json(path.read_bytes())
    if (settings.embedding_model, settings.qdrant_url) != (snapshot.embedding_model, snapshot.qdrant_url):
        raise ValueError("Qdrant URL or embedding model differs from active index settings. Rebuild the index.")
    return snapshot


def ingest(settings: Settings, image_root: Path) -> list[Chunk]:
    manifest = load_manifest(settings.manifest_path)
    sources = chapter_inputs(settings.pdf_dir, manifest)
    parser = PDFParser(settings.parser, image_root)
    captioner = Captioner(settings)
    chunks = []
    for source in sources:
        chapter = manifest[source.source_file]
        batch = list(chunk_blocks(parser.parse(source, chapter), source, chapter,
                                  settings.pdf_dir, image_root, settings, captioner))
        if not any(chunk.artifact_type == "narrative" for chunk in batch):
            raise ValueError(f"No narrative extracted from {source.source_file}. Check its input and try Docling.")
        counts = Counter(chunk.artifact_type for chunk in batch)
        log.info("Class %d chapter %d (%s): %s", chapter.class_grade, chapter.chapter_num,
                 source.path.name, dict(counts))
        chunks.extend(batch)
    return chunks


def build(settings: Settings, ingest_only: bool = False) -> Snapshot | None:
    if not ingest_only and find_spec("qdrant_client") is None:
        raise RuntimeError("Qdrant is required for a full build. Install the project dependencies.")
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(settings.index_dir / ".build.lock"), timeout=0):
        generation = uuid4().hex
        directory = settings.index_dir / generation
        directory.mkdir()
        chunks = ingest(settings, settings.image_dir / generation)
        SparseIndex(chunks).save(directory / "bm25.json")
        if ingest_only:
            log.info("Ingested %d chunks to %s. Active snapshot was not changed.", len(chunks), directory)
            return None
        snapshot = Snapshot(generation=generation, collection=f"{settings.collection}_{generation}",
                            embedding_model=settings.embedding_model, qdrant_url=settings.qdrant_url,
                            chunks=len(chunks))
        index = DenseIndex(settings, directory, snapshot.collection)
        try:
            index.build(chunks)
        finally:
            index.close()
        temp = directory / "active.json"
        temp.write_text(snapshot.model_dump_json(indent=2), encoding="utf-8")
        temp.replace(settings.index_dir / "active.json")
        log.info("Published %d chunks in snapshot %s", len(chunks), generation)
        return snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ingest-only", action="store_true", help="Extract pages and build BM25 without publishing.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    build(Settings(), args.ingest_only)


if __name__ == "__main__":
    main()
