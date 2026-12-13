"""Offline unit tests plus real local Qdrant integration when installed."""
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import pymupdf
import pytest

from src.config import Settings
from src.evaluation.run_eval import load_dataset, measure
from src.generation.synthesizer import ABSTAIN, Synthesizer, render_answer
from src.indexing.dense_index import DenseIndex
from src.indexing.sparse_index import SparseIndex, tokenize
from src.ingestion.chunker import chunk_blocks
from src.ingestion.corpus import ChapterInput
from src.ingestion.parser import PDFParser
from src.ingestion.vlm_captioner import Captioner
from src.retrieval.hybrid_retriever import HybridRetriever, reciprocal_rank_fusion
from src.schema import Chunk, Filters, Hit, load_manifest, parse_filename

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def manifest():
    return load_manifest(ROOT / "data" / "manifest.json")


def sample(manifest, prefix, text="Sample text", page=12, **extra):
    filename, chapter = next((name, c) for name, c in manifest.items() if name.startswith(prefix))
    return Chunk(**chapter.model_dump(), chunk_id=uuid4(), source_file=filename,
                 pdf_file=filename, pdf_page=1, page_num=page,
                 artifact_type=extra.pop("artifact_type", "narrative"), text=text, **extra)


@pytest.mark.parametrize(("name", "expected"), [
    ("class11_p1_ch01_writing_and_city_life.pdf", (11, 1, 1, "writing_and_city_life")),
    ("class12_p2_ch05_through_the_eyes_of_travellers.pdf", (12, 2, 5, "through_the_eyes_of_travellers")),
    ("class12_p3_ch12_framing_the_constitution.pdf", (12, 3, 12, "framing_the_constitution")),
])
def test_filename(name, expected):
    assert parse_filename(name) == expected


@pytest.mark.parametrize("name", ["class11_p2_ch01_title.pdf", "class12_p1_ch05_title.pdf",
                                 "class12_p3_ch13_title.pdf", "../class11_p1_ch01_title.pdf"])
def test_invalid_filename(name):
    with pytest.raises(ValueError):
        parse_filename(name)


def test_manifest_is_complete(manifest):
    assert sum(c.class_grade == 11 for c in manifest.values()) == 7
    assert sum(c.class_grade == 12 for c in manifest.values()) == 12


def test_rrf_combines_rank_and_keeps_native_scores(manifest):
    a, b, c = [sample(manifest, p) for p in ("class11_p1_ch01", "class12_p1_ch01", "class12_p1_ch02")]
    rankings = [[(a, .8), (b, .4), (b, .3)], [(c, 5), (b, 2)]]
    hits = reciprocal_rank_fusion(rankings, 60)
    assert hits[0].chunk == b
    assert hits[0].rrf_score == pytest.approx(2 / 62)
    assert (hits[0].dense_score, hits[0].sparse_score) == (.4, 2)


def test_bm25_filters_before_limit_and_round_trips(manifest, tmp_path):
    roman = sample(manifest, "class11_p1_ch02", "Pax Romana and the Roman empire")
    mughal = sample(manifest, "class12_p2_ch08", "Sulh-i-kul and Mansabdari in the Mughal empire")
    other = sample(manifest, "class12_p3_ch12", "The Constitution established a republic")
    sparse = SparseIndex([roman, mughal, other])
    path = tmp_path / "bm25.json"
    sparse.save(path)
    loaded = SparseIndex.load(path)
    filtered = Filters(class_grade=12, curriculum="Indian History", era="Early Modern", chapter_num=8,
                       chapters=((12, 8), (11, 1)), start_year=1650, end_year=1800)
    assert [c for c, _ in loaded.search("empire", filtered, 1)] == [mughal]
    assert loaded.search("empire", Filters(start_year=1800), 20) == []
    assert loaded.search("nooverlap", Filters(), 20) == []
    assert {"sulh-i-kul", "sulh_i_kul", "meiji_restoration", "1857", "pax_romana"} <= set(
        tokenize("Sulh‑i‑kul. Meiji Restoration; 1857 Pax Romana"))


def test_chunker_keeps_box_intact_and_crops_visual(manifest, tmp_path):
    name = next(iter(manifest))
    path = tmp_path / name
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((50, 110), "1.1 Cities and records", fontsize=13)
        page.insert_text((50, 140), "Scribes recorded grain received at the temple.", fontsize=10)
        page.insert_text((55, 180), "Source 1", fontsize=11)
        page.draw_rect(pymupdf.Rect(50, 205, 350, 305), color=(.2, .2, .2), fill=(1, .9, .8))
        expected = "The tablet described the grain and labour of the city."
        page.insert_text((60, 245), expected, fontsize=10)
        page.insert_text((60, 265), "The other line is part of the same callout.", fontsize=10)
        image = np.full((90, 100, 3), 116, dtype=np.uint8)
        pixmap = pymupdf.Pixmap(pymupdf.csRGB, 100, 90, image.tobytes(), False)
        page.insert_image(pymupdf.Rect(53, 340, 270, 550), pixmap=pixmap)
        page.insert_text((55, 567), "Fig. 1.1 A clay tablet", fontsize=10)
        doc.save(path)
    settings = Settings(pdf_dir=tmp_path, image_dir=tmp_path / "images", parser="pymupdf",
                        chunk_words=32, overlap_words=3)
    source = ChapterInput(name, path, range(1))
    parser = PDFParser("pymupdf", settings.image_dir)
    chunks = list(chunk_blocks(parser.parse(source, manifest[name]), source, manifest[name],
                              tmp_path, settings.image_dir, settings, Captioner(settings)))
    callout, = [c for c in chunks if c.artifact_type == "primary_source_box"]
    assert expected in callout.text and "same callout" in callout.text
    visual, = [c for c in chunks if c.artifact_type == "visual_artifact"]
    assert "clay tablet" in visual.caption
    assert (settings.image_dir / visual.image_path).is_file()
    assert visual.citation == "[Class 11, Ch. 1, p. 1]"
    assert all(expected not in c.text for c in chunks if c.artifact_type == "narrative")


def test_synthesis_attaches_image_and_validates_citations(manifest, tmp_path, monkeypatch):
    data = b"fixture image bytes"
    (tmp_path / "crop.png").write_bytes(data)
    chunk = sample(manifest, "class12_p1_ch01", "A Harappan seal", image_path="crop.png",
                   artifact_type="visual_artifact")
    synthesis = Synthesizer(Settings(image_dir=tmp_path, answer_provider="openai"))

    def complete(instructions, prompt, images, max_tokens):
        assert json.loads(prompt)["evidence"][0]["citation"] == chunk.citation
        assert len(images) == 1 and images[0].data == data and chunk.citation in images[0].label
        return json.dumps({"claims": [{"text": "The figure shows a seal.", "citations": [chunk.citation]}]})

    monkeypatch.setattr(synthesis.client, "complete", complete)
    assert synthesis.answer("What does it show?", [Hit(chunk=chunk)]).endswith(chunk.citation)
    assert render_answer('{"claims":[{"text":"Unsupported","citations":["[Class 11, Ch. 1, p. 1]"]}]}',
                         {chunk.citation}) == ABSTAIN
    assert render_answer('{"claims":[]}', {chunk.citation}) == ABSTAIN


def test_evaluation_counts_evidence_groups_and_first_hit(manifest):
    questions = load_dataset(ROOT / "src" / "evaluation" / "eval_dataset.json")
    assert len(questions) == 38
    assert sum(not q.answerable for q in questions) == 6
    comparison = next(q for q in questions if q.category == "comparative")
    target = comparison.evidence[0]
    relevant = sample(manifest, f"class{target.class_grade}_p1_ch{target.chapter_num:02}", page=target.pages[0])
    unrelated = sample(manifest, "class12_p3_ch12")
    assert measure([Hit(chunk=unrelated), Hit(chunk=relevant), Hit(chunk=relevant)], comparison.evidence) == (.5, .5)


def test_retrieval_modes_share_dense_candidates_but_rerank_separately(manifest):
    roman = sample(manifest, "class11_p1_ch02", "Roman empire")
    mughal = sample(manifest, "class12_p2_ch08", "Mughal empire")
    retriever = HybridRetriever.__new__(HybridRetriever)
    retriever.settings = Settings(top_k=2)
    retriever.sparse = SparseIndex([roman, mughal])

    class DenseFixture:
        def search(self, query, filters, limit):
            assert limit == 20 and query == "Mughal empire"
            return [(roman, .9), (mughal, .8)]

    class RerankerFixture:
        def rerank(self, query, hits):
            return sorted(hits, key=lambda hit: "Mughal" not in hit.chunk.text)

    retriever.dense = DenseFixture()
    retriever.reranker = RerankerFixture()
    ranked = retriever.compare("Mughal empire", Filters(), ("dense", "hybrid", "reranked"))
    assert ranked["dense"][0].chunk == roman
    assert ranked["dense"][0].sparse_score is None
    assert all(hit.rrf_score for hit in ranked["hybrid"])
    assert ranked["reranked"][0].chunk == mughal


def test_local_qdrant_filters_and_hybrid_pipeline(manifest, tmp_path, monkeypatch):
    pytest.importorskip("qdrant_client")

    class Encoder:
        def get_sentence_embedding_dimension(self):
            return 2

        def encode(self, values, **kwargs):
            if isinstance(values, str):
                return np.array([1., 0.])
            return np.array([[1., 0.] if "Roman" in value else [.8, .6] for value in values])

    from src.indexing.build_index import Snapshot

    generation = uuid4().hex
    state = Snapshot(generation=generation, collection="test", embedding_model=Settings().embedding_model,
                     qdrant_url=None, chunks=2)
    settings = Settings(index_dir=tmp_path)
    directory = tmp_path / generation
    directory.mkdir()
    monkeypatch.setattr(DenseIndex, "encoder", Encoder())
    roman = sample(manifest, "class11_p1_ch02", "Roman empire")
    mughal = sample(manifest, "class12_p2_ch08", "Mughal empire")
    SparseIndex([roman, mughal]).save(directory / "bm25.json")
    index = DenseIndex(settings, directory, state.collection)
    try:
        index.build([roman, mughal])
    finally:
        index.close()
    with HybridRetriever(settings, state) as retriever:
        monkeypatch.setattr(retriever.reranker, "rerank", lambda query, hits: hits)
        filters = Filters(chapters=((12, 8), (11, 1)), era="Early Modern", start_year=1600)
        ranked = retriever.compare("empire", filters, ("dense", "hybrid", "reranked"))
        assert all([h.chunk for h in hits] == [mughal] for hits in ranked.values())
