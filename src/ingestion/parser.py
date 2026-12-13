"""Read PDF layout, identify source callouts, and crop visual evidence."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import logging
from pathlib import Path
import re

import pymupdf

from src.ingestion.corpus import ChapterInput
from src.schema import Artifact, Chapter

log = logging.getLogger(__name__)
CAPTION = re.compile(r"^(?:fig(?:ure)?\.?\s*\d|map\s*\d|plate\s*\d)", re.I)
SOURCE = re.compile(r"^source\s+\d+\s*$", re.I)
NUMBERED = re.compile(r"^\d{1,2}(?:\.\d{1,2})+\.?\s+\D|^\d{1,2}\.\s+[A-Z]")
FOOTER = re.compile(r"^(?:reprint\s+\d|rationalised\s+20|not to be republished)", re.I)


@dataclass(frozen=True)
class Block:
    kind: Artifact
    page: int
    pdf_page: int
    text: str
    heading: bool = False
    image_path: str | None = None
    caption: str | None = None


@dataclass(frozen=True)
class TextBox:
    rect: pymupdf.Rect
    text: str
    heading: bool = False


def _text_boxes(page: pymupdf.Page) -> tuple[list[TextBox], int | None]:
    boxes, printed = [], None
    for entry in page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]:
        spans = [s for line in entry["lines"] for s in line["spans"] if s["text"].strip()]
        if not spans:
            continue
        lines = ["".join(s["text"] for s in line["spans"]).strip() for line in entry["lines"]]
        text = re.sub(r"(?<=\w)-\n(?=[a-z])", "", "\n".join(lines))
        text = " ".join(text.split())
        rect = pymupdf.Rect(entry["bbox"])
        # Read folios at span level since opening title blocks can extend into the body.
        for span in spans:
            y = span["bbox"][1] / page.rect.height
            if (y < .125 or y > .969) and span["size"] <= 16 and re.fullmatch(r"\d{1,3}", span["text"].strip()):
                printed = int(span["text"])
                break
        if rect.y0 < page.rect.height * .125 or rect.y0 >= page.rect.height * .969:
            continue
        if not text or FOOTER.match(text) or not any(c.isalnum() for c in text):
            continue
        heading = bool(NUMBERED.match(text)) or (
            len(text.split()) <= 15 and all("bold" in s["font"].lower() and s["size"] >= 11.5 for s in spans)
        )
        boxes.append(TextBox(rect, text, heading))
    return boxes, printed


def _overlap(a: pymupdf.Rect, b: pymupdf.Rect) -> float:
    return (a & b).get_area() / max(1, min(a.get_area(), b.get_area()))


def _contained(box: pymupdf.Rect, region: pymupdf.Rect) -> bool:
    return (box & region).get_area() >= .85 * box.get_area() > 0


def _source_groups(boxes: list[TextBox], drawings: list, page: pymupdf.Page) -> list[tuple[TextBox, set[int]]]:
    frames = [d["rect"] for d in drawings if d["type"] == "fs"
              and 80 < d["rect"].width < page.rect.width * .9 and d["rect"].height > 32]
    groups, claimed = [], set()
    for i, label in enumerate(boxes):
        if not SOURCE.match(label.text):
            continue
        candidates = [r for r in frames if -12 <= r.y0 - label.rect.y1 <= 85
                      and r.x0 - 15 <= label.rect.x0 <= r.x1]
        frame = min(candidates, key=lambda r: (abs(r.y0 - label.rect.y1), r.get_area()), default=None)
        if frame is None:
            continue
        region = pymupdf.Rect(frame.x0 - 5, label.rect.y0, frame.x1 + 5, frame.y1 + 3)
        members = {j for j, box in enumerate(boxes) if _contained(box.rect, region)} | {i}
        if len(members) > 1:
            groups.append((label, members))
            claimed.update(members)
    for frame in sorted(frames, key=lambda r: r.get_area()):
        members = {j for j, box in enumerate(boxes) if _contained(box.rect, frame)}
        if not members or members & claimed:
            continue
        content = " ".join(boxes[j].text for j in sorted(members))
        if len(content.split()) >= 35 and (
            any(boxes[j].heading for j in members) or re.search(r"[“”‘’]|\btranslated\b", content)
        ):
            groups.append((boxes[min(members)], members))
            claimed.update(members)
    return groups


def _caption_distance(a: pymupdf.Rect, b: pymupdf.Rect) -> float:
    gap = max(a.y0 - b.y1, b.y0 - a.y1, 0)
    if min(a.x1, b.x1) - max(a.x0, b.x0) >= 12 and gap <= 58:
        return gap + abs((a.x0 + a.x1) - (b.x0 + b.x1)) * .055
    side_gap = max(a.x0 - b.x1, b.x0 - a.x1, 0)
    if min(a.y1, b.y1) - max(a.y0, b.y0) >= 12 and side_gap <= 115:
        return side_gap + 15 + abs(a.y0 - b.y0) * .12
    return float("inf")


def _raster_signature(info: dict) -> tuple:
    return (info["width"], info["height"], *(round(n, 1) for n in info["bbox"]))


def _native_figures(page: pymupdf.Page, drawings: list, recurring: set[tuple]) -> list[pymupdf.Rect]:
    # Ignore repeated page templates and watermarks as retrieval candidates.
    rects = [pymupdf.Rect(x["bbox"]) & page.rect for x in page.get_image_info()
             if _raster_signature(x) not in recurring]
    # Cluster adjacent vector paths so vector-only maps and plans can also be cropped.
    paths = [d["rect"] for d in drawings if d["type"] != "fs" and len(d["items"]) > 6
             and d["rect"].width >= 12 and d["rect"].height >= 12]
    for rect in paths:
        neighbors = [other for other in paths if _overlap(rect, other) >= .65]
        if len(neighbors) >= 3:
            for other in neighbors:
                rect = rect | other
            rects.append(rect & page.rect)
    return [r for r in rects if min(r.width, r.height) >= 34
            and 1900 <= r.get_area() < page.rect.get_area() * .77]


class PDFParser:
    def __init__(self, mode: str, image_dir: Path):
        self.mode, self.image_dir = mode, image_dir
        self.converter = None
        self.layout_cache: dict[Path, dict] = {}

    def _docling(self, path: Path) -> dict[int, tuple[list[TextBox], list[tuple[pymupdf.Rect, str]]]]:
        if self.mode == "pymupdf":
            return {}
        if path in self.layout_cache:
            return self.layout_cache[path]
        try:
            if self.converter is None:
                from docling.document_converter import DocumentConverter

                self.converter = DocumentConverter()
            result = self.converter.convert(path, raises_on_error=False)
            if result.status.value not in {"success", "partial_success"}:
                raise RuntimeError(f"Docling conversion ended with {result.status}")
            document = result.document
            records = defaultdict(lambda: ([], []))
            for item, _ in document.iterate_items():
                label = getattr(getattr(item, "label", None), "value", "")
                if label in {"page_header", "page_footer"}:
                    continue
                provenance = getattr(item, "prov", ())
                for prov in provenance[:1]:
                    page = document.pages[prov.page_no]
                    box = pymupdf.Rect(prov.bbox.to_top_left_origin(page.size.height).as_tuple())
                    texts, figures = records[prov.page_no - 1]
                    if label == "picture":
                        figures.append((box, item.caption_text(document).strip()))
                    elif text := getattr(item, "text", "").strip():
                        texts.append(TextBox(box, " ".join(text.split()), label in {"section_header", "title"}))
            self.layout_cache[path] = dict(records)
        except Exception:
            if self.mode == "docling":
                raise
            log.warning("Docling unavailable for %s. Using PyMuPDF.", path.name, exc_info=log.isEnabledFor(logging.DEBUG))
            if self.converter is None:
                self.mode = "pymupdf"
            self.layout_cache[path] = {}
        return self.layout_cache[path]

    def parse(self, source: ChapterInput, chapter: Chapter):
        """Yield page-scoped text and image blocks in layout order."""
        layout = self._docling(source.path)
        self.image_dir.mkdir(parents=True, exist_ok=True)
        with pymupdf.open(source.path) as doc:
            offset = source.printed_start
            probe = {i: _text_boxes(doc[i]) for i in source.pages[:8]}
            signatures = Counter(signature for i in source.pages[:6] for signature in {
                _raster_signature(info) for info in doc[i].get_image_info()
            })
            recurring = {signature for signature, count in signatures.items() if count >= 4}
            if offset is None:
                offsets = Counter(folio - i for i, (_, folio) in probe.items() if folio and folio > i)
                if offsets:
                    candidate, support = offsets.most_common(1)[0]
                    if support >= 2 or len(source.pages) == 1:
                        offset = candidate
            for index in source.pages:
                page = doc[index]
                native, _ = probe[index] if index in probe else _text_boxes(page)
                label = page.get_label()
                printed = (offset + index if offset is not None else
                           int(label) if label.isdecimal() and int(label) > 0 else index + 1)
                drawings = page.get_drawings()
                recognized, figures = layout.get(index, ([], []))
                source_groups = _source_groups(native, drawings, page)
                marked = set().union(*(members for _, members in source_groups))
                source_rects = [native[i].rect for i in marked]
                for _, members in source_groups:
                    yield Block("primary_source_box", printed, index + 1,
                                "\n".join(native[i].text for i in sorted(members,
                                          key=lambda i: (native[i].rect.y0, native[i].rect.x0))))

                stamps = [pymupdf.Rect(sig[2:]) & page.rect for sig in recurring]
                candidates = [(r, label) for r, label in figures
                              if not any((r & stamp).get_area() / max((r | stamp).get_area(), 1) >= .85
                                         for stamp in stamps)]
                for rect in sorted(_native_figures(page, drawings, recurring), key=lambda r: -r.get_area()):
                    if not any(_overlap(rect, box) >= .75 for box, _ in candidates):
                        candidates.append((rect, ""))
                caption_boxes = [b for b in native if CAPTION.match(b.text)]
                candidates.sort(key=lambda x: (x[0].y0, x[0].x0))
                assigned = defaultdict(list)
                for box in caption_boxes:
                    distance, candidate = min((_caption_distance(r, box.rect), i)
                                              for i, (r, _) in enumerate(candidates)) if candidates else (float("inf"), -1)
                    if distance != float("inf"):
                        assigned[candidate].append(box.text)
                for index_in_page, (rect, caption) in enumerate(candidates):
                    rect = rect & page.rect
                    if rect.is_empty or rect.get_area() < 500:
                        continue
                    caption = "\n".join(dict.fromkeys(x for x in (caption, *assigned[index_in_page]) if x))
                    if not caption:
                        # Class 11 often uses unnumbered small-font captions.
                        nearby = [b for b in native if not b.heading and len(b.text.split()) <= 22
                                  and not _contained(b.rect, rect) and b.rect.height <= 24]
                        near = min(nearby, key=lambda b: _caption_distance(rect, b.rect), default=None)
                        if near and _caption_distance(rect, near.rect) <= 22:
                            caption = near.text
                    image = (f"class{chapter.class_grade}_p{chapter.part}_ch{chapter.chapter_num:02d}"
                             f"_p{printed}_fig{index_in_page + 1}.png")
                    page.get_pixmap(matrix=pymupdf.Matrix(2, 2), clip=rect, alpha=False).save(self.image_dir / image)
                    labels = [b.text for b in native if _contained(b.rect, rect) and len(b.text.split()) <= 15]
                    text = caption
                    if labels:
                        text += "\nVisible PDF text: " + "; ".join(dict.fromkeys(labels))
                    yield Block("visual_artifact", printed, index + 1, text.strip(), image_path=image, caption=caption)

                # Docling reading order is preferred; use native block order on fallback pages.
                narrative = recognized or [box for i, box in enumerate(native) if i not in marked]
                for box in narrative:
                    if CAPTION.match(box.text) or SOURCE.match(box.text) or FOOTER.match(box.text):
                        continue
                    if any(_contained(box.rect, r) for r in source_rects):
                        continue
                    if any(_contained(box.rect, r) for r, _ in candidates):
                        continue
                    yield Block("narrative", printed, index + 1, box.text, box.heading)
