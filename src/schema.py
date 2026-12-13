"""Validated corpus, provenance, and retrieval models."""
import re
from pathlib import Path
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, TypeAdapter, model_validator

Grade = Literal[11, 12]
Curriculum = Literal["World History", "Indian History"]
Era = Literal["Ancient", "Medieval", "Early Modern", "Modern"]
Artifact = Literal["narrative", "primary_source_box", "visual_artifact"]
FILENAME = re.compile(r"class(11|12)_p([1-3])_ch(\d{2})_([a-z0-9]+(?:_[a-z0-9]+)*)\.pdf")


def parse_filename(name: str) -> tuple[int, int, int, str]:
    """Return class, part, rationalised chapter number, and slug."""
    match = FILENAME.fullmatch(name)
    if not match:
        raise ValueError(f"Invalid NCERT chapter filename: {name}")
    grade, part, chapter = map(int, match.groups()[:3])
    expected_part = 1 if grade == 11 else (chapter - 1) // 4 + 1
    if not 1 <= chapter <= (7 if grade == 11 else 12) or part != expected_part:
        raise ValueError(f"Invalid grade/part/chapter combination: {name}")
    return grade, part, chapter, match[4]


class Chapter(BaseModel):
    class_grade: Grade
    curriculum: Curriculum
    book: str
    part: int
    chapter_num: int
    chapter_title: str
    era: Era
    region: str
    start_year: int
    end_year: int

    @model_validator(mode="after")
    def validate_chapter(self) -> "Chapter":
        expected = "World History" if self.class_grade == 11 else "Indian History"
        if self.curriculum != expected or self.start_year > self.end_year:
            raise ValueError("Invalid curriculum or chapter date range")
        return self


def load_manifest(path: Path) -> dict[str, Chapter]:
    chapters = TypeAdapter(dict[str, Chapter]).validate_json(path.read_bytes())
    keys = set()
    for name, chapter in chapters.items():
        key = (chapter.class_grade, chapter.part, chapter.chapter_num)
        if parse_filename(name)[:3] != key or key in keys:
            raise ValueError(f"Conflicting manifest entry: {name}")
        keys.add(key)
    expected = {(g, 1 if g == 11 else (n - 1) // 4 + 1, n)
                for g, count in ((11, 7), (12, 12)) for n in range(1, count + 1)}
    if keys != expected:
        raise ValueError("Expected seven Class 11 and twelve Class 12 chapters")
    return chapters


class Chunk(Chapter):
    chunk_id: UUID
    source_file: str
    pdf_file: str
    pdf_page: int = Field(ge=1)
    page_num: int = Field(ge=1)
    section: str = ""
    artifact_type: Artifact
    text: str = Field(min_length=1)
    image_path: str | None = None
    caption: str | None = None
    visual_kind: str | None = None

    @property
    def citation(self) -> str:
        return f"[Class {self.class_grade}, Ch. {self.chapter_num}, p. {self.page_num}]"

    @property
    def search_text(self) -> str:
        # Preserve long atomic evidence for synthesis while embedding representative passages.
        words = self.text.split()
        body = self.text if len(words) <= 300 else " ".join(words[:190] + words[-110:])
        return "\n".join(dict.fromkeys(x for x in (self.chapter_title, self.section, body) if x))

    @property
    def keyword_text(self) -> str:
        return "\n".join(dict.fromkeys(x for x in (self.chapter_title, self.section, self.text) if x))


class Filters(BaseModel):
    class_grade: Grade | Literal["All"] = "All"
    curriculum: Curriculum | None = None
    era: Era | None = None
    chapter_num: int | None = Field(default=None, ge=1, le=12)
    chapters: tuple[tuple[Grade, int], ...] = ()
    start_year: int | None = None
    end_year: int | None = None

    @model_validator(mode="after")
    def validate_dates(self) -> "Filters":
        if self.start_year is not None and self.end_year is not None and self.start_year > self.end_year:
            raise ValueError("start_year must precede or equal end_year")
        return self

    def matches(self, chunk: Chunk) -> bool:
        return (
            (self.class_grade == "All" or self.class_grade == chunk.class_grade)
            and (self.curriculum is None or self.curriculum == chunk.curriculum)
            and (self.era is None or self.era == chunk.era)
            and (self.chapter_num is None or self.chapter_num == chunk.chapter_num)
            and (not self.chapters or (chunk.class_grade, chunk.chapter_num) in self.chapters)
            and (self.start_year is None or chunk.end_year >= self.start_year)
            and (self.end_year is None or chunk.start_year <= self.end_year)
        )


class Hit(BaseModel):
    chunk: Chunk
    dense_score: float | None = None
    sparse_score: float | None = None
    rrf_score: float | None = None
    reranker_score: float | None = None
