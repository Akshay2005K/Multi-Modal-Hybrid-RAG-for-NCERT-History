"""Resolve nested inputs and account for section splits in the supplied reprint."""
from dataclasses import dataclass
from pathlib import Path

import pymupdf


@dataclass(frozen=True)
class ChapterInput:
    source_file: str
    path: Path
    pages: range
    printed_start: int | None = None


def chapter_inputs(pdf_dir: Path, names: dict) -> list[ChapterInput]:
    files: dict[str, Path] = {}
    for path in pdf_dir.rglob("*"):
        if path.is_file() and path.name in names:
            if path.name in files:
                raise ValueError(f"Duplicate PDF basename: {path.name}")
            files[path.name] = path
    if missing := names.keys() - files.keys():
        raise FileNotFoundError(f"Missing chapter PDFs under {pdf_dir}: {', '.join(sorted(missing))}")

    plans = {}
    for name, path in files.items():
        with pymupdf.open(path) as doc:
            if not doc.page_count or doc.needs_pass:
                raise ValueError(f"Empty or password-protected PDF: {path}")
            plans[name] = ChapterInput(name, path, range(doc.page_count))
            grade, chapter = names[name].class_grade, names[name].chapter_num
            known = {1: (28, 8, "writing and city life"), 6: (30, 12, "displacing indigenous")}
            if grade == 11 and chapter in known:
                count, start, marker = known[chapter]
                if doc.page_count == count and marker in doc[start].get_text().lower():
                    plans[name] = ChapterInput(name, path, range(start, count), 1 if chapter == 1 else 123)
    roman, nomads = (next(n for n in names if n.startswith(prefix))
                     for prefix in ("class11_p1_ch02_", "class11_p1_ch03_"))
    with pymupdf.open(files[roman]) as doc, pymupdf.open(files[nomads]) as next_doc:
        if (doc.page_count == 48 and next_doc.page_count == 9
                and "nomadic empires" in doc[29].get_text().lower()
                and "changing traditions" in next_doc[0].get_text().lower()):
            plans[roman] = ChapterInput(roman, files[roman], range(9, 29), 29)
            plans[nomads] = ChapterInput(nomads, files[roman], range(29, 48), 29)
    return [plans[name] for name in names]
