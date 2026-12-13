"""Regression tests for the local interface contract."""
from types import SimpleNamespace
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest

from src.config import Settings
from src.generation.provider import ProviderRateLimitError
from src.schema import Chunk, Hit, load_manifest
from src.web_api import main


@pytest.fixture
def api(monkeypatch, tmp_path):
    settings = Settings(_env_file=None, image_dir=tmp_path, answer_provider="gemini")
    manifest = load_manifest(settings.manifest_path)
    filename, chapter = next(iter(manifest.items()))
    chunk = Chunk(**chapter.model_dump(), chunk_id=uuid4(), source_file=filename,
                  pdf_file=filename, pdf_page=19, page_num=19, text="Impression of a seal.",
                  artifact_type="visual_artifact", caption="A cylinder seal", image_path="seal.png")
    (tmp_path / "seal.png").write_bytes(b"fixture-image")
    calls = []

    class Retriever:
        sparse = SimpleNamespace(chunks=[chunk])

        def __init__(self, settings, snapshot):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def compare(self, question, filters, modes):
            calls.append((question, filters, modes))
            return {mode: [Hit(chunk=chunk, dense_score=0.7)] if filters.matches(chunk) else []
                    for mode in modes}

    monkeypatch.setattr(main, "HybridRetriever", Retriever)
    monkeypatch.setattr(main, "read_snapshot", lambda _: object())
    monkeypatch.setattr(main.Synthesizer, "answer", lambda *_: f"The figure shows a seal. {chunk.citation}")
    with TestClient(main.create_app(settings)) as client:
        yield client, chunk, calls


def test_catalog_compare_citations_and_figure(api):
    client, chunk, calls = api
    assert len(client.get("/api/catalog").json()["chapters"]) == 19
    response = client.post("/api/search", json={
        "question": "  What does the figure show?  ",
        "mode": "compare",
        "filters": {"class_grade": 11, "chapters": [[11, 1]]},
    })
    assert response.status_code == 200
    data = response.json()
    assert data["question"] == "What does the figure show?"
    assert [entry["mode"] for entry in data["results"]] == ["dense", "reranked"]
    assert calls[0][1].chapters == ((11, 1),)
    for entry in data["results"]:
        assert entry["status"] == "answered" and chunk.citation in entry["answer"]
    source = data["results"][0]["sources"][0]
    assert source["citation"] == chunk.citation
    assert client.get(source["figure_url"]).content == b"fixture-image"
    assert client.get(f"/api/figures/{uuid4()}").status_code == 404


def test_empty_query_and_empty_evidence(api):
    client, _, calls = api
    assert client.post("/api/search", json={"question": "  "}).status_code == 422
    assert not calls
    result = client.post("/api/search", json={"question": "What?", "filters": {"class_grade": 12}})
    assert result.json()["results"][0]["status"] == "abstained"
    assert result.json()["results"][0]["sources"] == []


def test_rate_limit_keeps_sources(api, monkeypatch):
    client, chunk, _ = api

    def limited(*_args):
        raise ProviderRateLimitError()

    monkeypatch.setattr(main.Synthesizer, "answer", limited)
    result = client.post("/api/search", json={"question": "What is shown?"}).json()["results"][0]
    assert result["status"] == "rate_limited"
    assert result["sources"][0]["citation"] == chunk.citation
