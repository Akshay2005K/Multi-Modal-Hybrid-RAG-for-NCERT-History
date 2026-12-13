"""Regression checks for routing, evaluation and rate-limit handling."""
import logging

import httpx
import pytest

from src.config import Settings
from src.evaluation.answer_judge import Assessment
from src.evaluation.run_eval import Evidence, Question, Result, answer_summary, evaluate_rows, paired_summary
from src.generation.provider import Completion, ProviderRateLimitError, VisionClient
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.query_plan import plan_query
from src.schema import Filters, Hit
from src.indexing.sparse_index import SparseIndex
from test_pipeline import manifest, sample


def test_plan_splits_shared_and_independent_topics():
    coordinated = plan_query("What were the uses of writing and calendars in Mesopotamia?")
    assert [part.question for part in coordinated] == [
        "What were the uses of writing in Mesopotamia?",
        "What were the uses of calendars in Mesopotamia?",
    ]
    assert all(part.chapters == ((11, 1),) for part in coordinated)
    assert "lunar months" in coordinated[1].keywords

    independent = plan_query("What did Mesopotamian writing record, and how was the calendar organised?")
    assert len(independent) == 2
    assert independent[1].chapters == ((11, 1),)
    assert "coins" in plan_query("How does numismatics help historians?")[0].keywords
    assert plan_query("What did port settlements export?")[0].chapters == ()


def test_comparison_routes_each_entity_and_honours_chapter_filter(manifest):
    roman = sample(manifest, "class11_p1_ch02", "Roman provincial administration", page=42)
    maurya = sample(manifest, "class12_p1_ch02", "Mauryan administration", page=32)
    retriever = HybridRetriever.__new__(HybridRetriever)
    retriever.settings = Settings()
    retriever.sparse = SparseIndex([roman, maurya])
    searches = []

    class DenseFixture:
        def search(self, question, filters, limit):
            searches.append(filters.chapters)
            return [(chunk, 1.0) for chunk in [roman, maurya] if filters.matches(chunk)]

    class RerankerFixture:
        def rerank(self, query, hits):
            return hits

    retriever.dense = DenseFixture()
    retriever.reranker = RerankerFixture()
    query = "Compare Roman provincial government with Mauryan administration."
    assert [h.chunk for h in retriever.search(query, Filters())] == [roman, maurya]
    assert searches == [((11, 2),), ((12, 2),)]
    assert [h.chunk for h in retriever.search(query, Filters(class_grade=12))] == [maurya]


def test_provider_logs_only_metadata_and_translates_quota(monkeypatch, caplog):
    client = VisionClient(Settings(), "ollama", "fixture")
    monkeypatch.setattr(client, "_complete", lambda *args: Completion("body", 12, 4))
    with caplog.at_level(logging.INFO):
        assert client.complete("instructions", "private query", [], 20) == "body"
    assert "input_tokens=12 output_tokens=4" in caplog.text
    assert "private query" not in caplog.text

    def limited(*_args):
        request = httpx.Request("POST", "https://example.invalid/model")
        response = httpx.Response(429, headers={"retry-after": "8"}, request=request)
        raise httpx.HTTPStatusError("sensitive endpoint detail", request=request, response=response)

    monkeypatch.setattr(client, "_complete", limited)
    with pytest.raises(ProviderRateLimitError) as caught:
        client.complete("instructions", "private query", [], 20)
    assert "8 seconds" in caught.value.user_message and "sources" in caught.value.user_message
    assert "sensitive endpoint detail" not in caplog.text


def test_paired_scores_skip_failures_and_reward_correct_abstention():
    rows = [
        Result(question_id="ok", answerable=True, mode="dense", citations=[], recall=.5,
               reciprocal_rank=.5, assessment=Assessment(faithfulness=1, answer_relevancy=.5, abstained=False),
               answer_status="scored"),
        Result(question_id="ok", answerable=True, mode="reranked", citations=[], recall=1,
               reciprocal_rank=.5, assessment=Assessment(faithfulness=1, answer_relevancy=1, abstained=False),
               answer_status="scored"),
        Result(question_id="negative", answerable=False, mode="dense", citations=[],
               assessment=Assessment(faithfulness=0, answer_relevancy=0, abstained=True),
               answer_status="scored"),
        Result(question_id="negative", answerable=False, mode="reranked", citations=[], answer_status="rate_limited"),
    ]
    assert paired_summary(rows, "retrieval")["reranked"] == 1
    answers = paired_summary(rows, "answer")
    assert answers["paired"] == 1 and answers["reranked"] == 1
    assert answer_summary(rows)["dense"]["abstention_accuracy"] == 1


def test_answer_eval_includes_negatives_and_stops_after_quota(manifest):
    chunk = sample(manifest, "class11_p1_ch01", "Mari traded by river", page=24)
    hit = Hit(chunk=chunk)
    questions = [
        Question(id="known", category="world", question="How did Mari trade?",
                 evidence=[Evidence(class_grade=11, chapter_num=1, pages=[24])],
                 required_points=["Mari traded by river"]),
        Question(id="unknown", category="unanswerable", question="What phone did Zimrilim use?",
                 evidence=[], answerable=False),
    ]

    class Retriever:
        sparse = SparseIndex([chunk])

        def compare(self, question, filters, modes):
            return {mode: [hit] for mode in modes}

    class Synth:
        calls = 0

        def answer(self, query, hits):
            self.calls += 1
            if self.calls == 3:
                raise ProviderRateLimitError()
            return f"Mari traded by river. {chunk.citation}"

    class Judge:
        def assess(self, question, points, answer, hits):
            return Assessment(faithfulness=1, answer_relevancy=1, abstained=False)

    synth = Synth()
    results = evaluate_rows(Retriever(), questions, synth, Judge())
    assert paired_summary(results, "answer") == {
        "dense": 0, "reranked": 0, "ties": 1, "paired": 1,
        "rates": {"dense": 0, "reranked": 0, "ties": 1},
    }
    assert synth.calls == 3
    assert [r.answer_status for r in results if not r.answerable] == ["rate_limited", "skipped_after_rate_limit"]
