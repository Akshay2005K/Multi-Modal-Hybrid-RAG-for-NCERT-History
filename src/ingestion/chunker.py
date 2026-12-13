"""Create deterministic page-cited chunks and preserve callouts intact."""
from collections.abc import Iterable, Iterator
from pathlib import Path
import re
from uuid import NAMESPACE_URL, uuid5

from src.config import Settings
from src.ingestion.corpus import ChapterInput
from src.ingestion.parser import Block
from src.ingestion.vlm_captioner import Captioner
from src.schema import Chapter, Chunk


def visual_kind(text: str) -> str:
    for pattern, kind in [
        (r"\bmap\b", "map"),
        (r"\bcoin", "coin"),
        (r"\b(?:inscription|edict|cuneiform|tablet)", "inscription"),
        (r"\b(?:plan|layout|architecture|architectural)\b", "architectural_plan"),
        (r"\b(?:painting|artwork|fresco|sketch|drawing)\b", "artwork"),
    ]:
        if re.search(pattern, text, re.I):
            return kind
    return "figure"


def narrative_windows(text: str, size: int, overlap: int) -> Iterator[str]:
    """Pack sentences while using word windows for unusually long sentences."""
    sentences = re.split(r"(?<=[.!?])\s+|\n{2,}", text)
    words: list[str] = []
    for sentence in sentences:
        parts = sentence.split()
        if not parts:
            continue
        if words and len(words) + len(parts) > size:
            yield " ".join(words)
            words = words[-min(overlap, size - 1):] if overlap else []
        words.extend(parts)
        while len(words) > size:
            yield " ".join(words[:size])
            words = words[size - overlap:]
    if words:
        yield " ".join(words)


def chunk_blocks(blocks: Iterable[Block], source: ChapterInput, chapter: Chapter, pdf_dir: Path,
                 image_root: Path, settings: Settings, captioner: Captioner) -> Iterator[Chunk]:
    section, pending = "", []
    current_page: int | None = None
    pdf_file = source.path.relative_to(pdf_dir).as_posix()
    image_prefix = image_root.relative_to(settings.image_dir)
    ordinal = 0

    def emit(block: Block, text: str, **extra) -> Chunk:
        nonlocal ordinal
        ordinal += 1
        stable = f"ncert:{source.source_file}:{block.pdf_page}:{ordinal}"
        return Chunk(**chapter.model_dump(), chunk_id=uuid5(NAMESPACE_URL, stable),
                     source_file=source.source_file, pdf_file=pdf_file, pdf_page=block.pdf_page,
                     page_num=block.page, section=section, artifact_type=block.kind, text=text, **extra)

    def flush():
        if pending:
            text = "\n\n".join(b.text for b in pending)
            for window in narrative_windows(text, settings.chunk_words, settings.overlap_words):
                yield emit(pending[0], window)
            pending.clear()

    for block in blocks:
        if block.page != current_page:
            yield from flush()
            current_page = block.page
        if block.kind == "visual_artifact":
            assert block.image_path is not None
            description = captioner.describe(image_root / block.image_path, block.text, chapter.chapter_title)
            text = "\n".join(x for x in (block.text, description) if x) or "Uncaptioned textbook illustration."
            yield emit(block, text, image_path=(image_prefix / block.image_path).as_posix(),
                       caption=block.caption, visual_kind=visual_kind(text))
        elif block.kind == "primary_source_box":
            yield emit(block, block.text)
        elif block.heading:
            yield from flush()
            section = block.text
            pending.append(block)
        else:
            pending.append(block)
    yield from flush()
