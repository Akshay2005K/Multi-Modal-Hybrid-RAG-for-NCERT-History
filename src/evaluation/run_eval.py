"""Measure retrieval, optional answer quality, and paired mode win rates."""
import argparse
from collections import defaultdict
import json
import logging
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, Field, TypeAdapter, model_validator

from src.config import Settings
from src.evaluation.answer_judge import AnswerJudge, Assessment
from src.generation.provider import ProviderRateLimitError
from src.generation.synthesizer import Synthesizer
from src.retrieval.hybrid_retriever import HybridRetriever, Mode
from src.schema import Artifact, Chunk, Filters, Grade, Hit

log = logging.getLogger(__name__)


class Evidence(BaseModel):
    class_grade: Grade
    chapter_num: int = Field(ge=1, le=12)
    pages: list[int] = Field(min_length=1)
    artifact_type: Artifact | None = None
    caption_contains: str | None = None

    def matches(self, chunk: Chunk) -> bool:
        return (
            (self.class_grade, self.chapter_num) == (chunk.class_grade, chunk.chapter_num)
            and chunk.page_num in self.pages
            and (self.artifact_type is None or self.artifact_type == chunk.artifact_type)
            and (self.caption_contains is None or self.caption_contains.casefold() in (chunk.caption or "").casefold())
        )


class Question(BaseModel):
    id: str
    category: Literal["world", "indian", "comparative", "visual", "unanswerable"]
    question: str
    evidence: list[Evidence]
    answerable: bool = True
    required_points: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_evidence(self) -> "Question":
        if self.answerable != bool(self.evidence):
            raise ValueError("Only answerable questions may have gold evidence.")
        if self.answerable == (self.category == "unanswerable"):
            raise ValueError("Question category and answerability disagree.")
        return self


DATASET = Path(__file__).with_name("eval_dataset.json")
MODES: dict[Mode, str] = {
    "dense": "Dense only", "hybrid": "Dense + BM25 + RRF", "reranked": "Hybrid + Cross-Encoder",
}


class Result(BaseModel):
    question_id: str
    answerable: bool
    mode: Mode
    citations: list[str]
    recall: float | None = None
    reciprocal_rank: float | None = None
    answer: str | None = None
    assessment: Assessment | None = None
    answer_status: str | None = None
    answer_latency_ms: float | None = None


def load_dataset(path: Path) -> list[Question]:
    questions = TypeAdapter(list[Question]).validate_json(path.read_bytes())
    if not questions or len({q.id for q in questions}) != len(questions):
        raise ValueError("Expected a nonempty benchmark with unique question IDs.")
    return questions


def measure(hits: list[Hit], targets: list[Evidence]) -> tuple[float, float]:
    """Score gold evidence groups at rank 5, allowing alternate pages in each group."""
    if not targets:
        raise ValueError("Recall and reciprocal rank require answerable questions.")
    covered = set()
    reciprocal = 0.0
    for rank, hit in enumerate(hits[:5], 1):
        found = {i for i, target in enumerate(targets) if target.matches(hit.chunk)}
        if found and not reciprocal:
            reciprocal = 1 / rank
        covered.update(found)
    return len(covered) / len(targets), reciprocal


def evaluate_rows(retriever: HybridRetriever, questions: list[Question],
                  synth: Synthesizer | None = None, judge: AnswerJudge | None = None) -> list[Result]:
    corpus = retriever.sparse.chunks
    absent = [q.id for q in questions if any(not any(target.matches(c) for c in corpus) for target in q.evidence)]
    if absent:
        raise ValueError(f"Benchmark evidence missing from this edition/index: {', '.join(absent)}")
    rows = []
    quota_exceeded = False
    for q in questions:
        if not q.answerable and synth is None:
            continue
        modes = tuple(MODES) if q.answerable else ("dense", "reranked")
        ranked = retriever.compare(q.question, Filters(), modes)
        log.info("evaluated question=%s modes=%s", q.id, ",".join(ranked))
        for mode, hits in ranked.items():
            hits = hits[:5]
            row = Result(question_id=q.id, answerable=q.answerable, mode=mode,
                         citations=[hit.chunk.citation for hit in hits])
            if q.answerable:
                row.recall, row.reciprocal_rank = measure(hits, q.evidence)
            rows.append(row)
            if synth is None or judge is None or mode == "hybrid":
                continue
            if quota_exceeded:
                row.answer_status = "skipped_after_rate_limit"
                continue
            try:
                started = perf_counter()
                row.answer = synth.answer(q.question, hits)
                row.answer_latency_ms = round((perf_counter() - started) * 1000, 1)
                row.assessment = judge.assess(q.question, q.required_points, row.answer, hits)
                row.answer_status = "scored"
            except ProviderRateLimitError:
                quota_exceeded = True
                row.answer_status = "rate_limited"
            except Exception as exc:
                row.answer_status = f"failed:{type(exc).__name__}"
                log.warning("answer assessment failed question=%s mode=%s (%s)", q.id, mode, type(exc).__name__)
    return rows


def retrieval_summary(rows: list[Result]) -> dict[Mode, tuple[float, float]]:
    scores = defaultdict(list)
    for row in rows:
        if row.recall is not None and row.reciprocal_rank is not None:
            scores[row.mode].append((row.recall, row.reciprocal_rank))
    return {mode: (mean(x[0] for x in values), mean(x[1] for x in values))
            for mode, values in scores.items()}


def evaluate(retriever: HybridRetriever, questions: list[Question]) -> dict[Mode, tuple[float, float]]:
    return retrieval_summary(evaluate_rows(retriever, questions))


def paired_summary(rows: list[Result], dimension: Literal["retrieval", "answer"]) -> dict:
    """Compare the same questions and exclude absent scores from the denominator."""
    paired = defaultdict(dict)
    for row in rows:
        if dimension == "retrieval":
            value = (row.recall, row.reciprocal_rank) if row.recall is not None else None
        else:
            value = row.assessment.quality(row.answerable) if row.assessment is not None else None
        if value is not None and row.mode in ("dense", "reranked"):
            paired[row.question_id][row.mode] = value
    counts = {"dense": 0, "reranked": 0, "ties": 0}
    for pair in paired.values():
        if pair.keys() >= {"dense", "reranked"}:
            dense, hybrid = pair["dense"], pair["reranked"]
            counts["ties" if dense == hybrid else "dense" if dense > hybrid else "reranked"] += 1
    total = sum(counts.values())
    return {**counts, "paired": total, "rates": {k: v / total if total else None for k, v in counts.items()}}


def answer_summary(rows: list[Result]) -> dict:
    summary = {}
    for mode in ("dense", "reranked"):
        eligible = [r for r in rows if r.mode == mode and r.answer_status is not None]
        scored = [r for r in eligible if r.assessment is not None]
        positives = [r.assessment for r in scored if r.answerable and not r.assessment.abstained]
        negatives = [r.assessment for r in scored if not r.answerable]
        relevant = [r.assessment for r in scored if r.answerable]
        summary[mode] = {
            "attempted_or_skipped": len(eligible), "scored": len(scored),
            "faithfulness": mean(a.faithfulness for a in positives) if positives else None,
            "answer_relevancy": mean(a.answer_relevancy for a in relevant) if relevant else None,
            "abstention_accuracy": mean(a.abstained for a in negatives) if negatives else None,
            "answerable_scored": len(relevant), "unanswerable_scored": len(negatives),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--ids", nargs="+", help="Evaluate only these question IDs.")
    parser.add_argument("--answers", action="store_true", help="Generate and judge answers via the configured provider.")
    parser.add_argument("--judge-provider", choices=("openai", "gemini", "ollama"))
    parser.add_argument("--judge-model")
    parser.add_argument("--output", type=Path, help="Save per-question metrics as JSON.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    questions = load_dataset(args.dataset)
    if args.ids:
        unknown = set(args.ids) - {q.id for q in questions}
        if unknown:
            parser.error(f"Unknown question IDs: {', '.join(sorted(unknown))}")
        questions = [q for q in questions if q.id in args.ids]
    settings = Settings()
    if settings.top_k < 5:
        parser.error("Set NCERT_TOP_K to at least 5 for Recall@5.")
    synth, judge = None, None
    if args.answers:
        if settings.answer_provider == "none":
            parser.error("Set NCERT_ANSWER_PROVIDER before running --answers.")
        if any(q.answerable and not q.required_points for q in questions):
            parser.error("Answer evaluation requires required_points for each answerable question.")
        synth = Synthesizer(settings)
        judge = AnswerJudge(settings, args.judge_provider or settings.answer_provider,
                            args.judge_model or (settings.answer_model if not args.judge_provider else None))

    with HybridRetriever(settings) as retriever:
        rows = evaluate_rows(retriever, questions, synth, judge)
    retrieval = retrieval_summary(rows)
    retrieval_wins = paired_summary(rows, "retrieval")
    print(f"\nNCERT benchmark ({sum(q.answerable for q in questions)} answerable, "
          f"{sum(not q.answerable for q in questions)} unanswerable)\n")
    print("| Retrieval mode             | Context Recall@5 | MRR@5 |")
    print("|----------------------------|-----------------:|------:|")
    for mode, label in MODES.items():
        if mode in retrieval:
            recall, mrr = retrieval[mode]
            print(f"| {label:26} | {recall:16.3f} | {mrr:5.3f} |")
    print("Paired retrieval wins (context recall, then reciprocal rank):", retrieval_wins)
    report = {"retrieval": retrieval, "retrieval_wins": retrieval_wins}
    if args.answers:
        report["answer_quality"] = answer_summary(rows)
        report["answer_wins"] = paired_summary(rows, "answer")
        report["answer_model"] = synth.client.model
        report["judge_model"] = judge.client.model
        print("Answer metrics (model-judged):", json.dumps(report["answer_quality"]))
        print("Paired answer wins:", report["answer_wins"])
        if not report["answer_wins"]["paired"]:
            print("No paired answer scores. Check provider errors and quota.")
    if args.output:
        args.output.write_text(json.dumps({**report, "rows": [r.model_dump(mode="json") for r in rows]},
                                          ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
