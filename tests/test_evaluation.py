from pathlib import Path

from rag_service.domain.models import ScoredChunk
from rag_service.evaluation.metrics import aggregate, case_metrics
from rag_service.evaluation.runner import EvaluationRunner, compare_reports, load_cases
from rag_service.ingestion.pipeline import IngestionService
from rag_service.retrieval.vector import VectorRetriever
from tests.fakes import HashEmbedder, InMemoryRepository

CORPUS = Path(__file__).parent.parent / "examples" / "corpus"
GOLDEN = Path(__file__).parent.parent / "examples" / "eval" / "golden.jsonl"


def test_case_metrics_hit_recall_mrr():
    assert case_metrics([False, True, False], 1, 2) == {"hit_rate": 1.0, "recall": 1.0, "mrr": 0.5}
    metrics = case_metrics([True, False, True], 2, 2)
    assert metrics["hit_rate"] == 1.0
    assert metrics["recall"] == 0.5
    assert metrics["mrr"] == 1.0
    assert case_metrics([False, False], 1, 2) == {"hit_rate": 0.0, "recall": 0.0, "mrr": 0.0}
    assert aggregate([{"hit_rate": 1.0, "recall": 0.5, "mrr": 1.0}, {"hit_rate": 0.0, "recall": 0.0, "mrr": 0.0}]) == {
        "hit_rate": 0.5,
        "recall": 0.25,
        "mrr": 0.5,
    }


def test_load_cases_and_compare_reports():
    cases = load_cases(GOLDEN)
    assert len(cases) == 6
    assert cases[0].question.startswith("员工入职")
    assert cases[1].total_relevant == 2
    baseline = {"summary": {"hit_rate": 0.8, "recall": 0.7, "mrr": 0.6}}
    better = {"summary": {"hit_rate": 0.9, "recall": 0.7, "mrr": 0.65}}
    worse = {"summary": {"hit_rate": 0.7, "recall": 0.7, "mrr": 0.65}}
    assert compare_reports(baseline, better)["passed"] is True
    result = compare_reports(baseline, worse)
    assert result["passed"] is False
    assert result["regressions"] == ["hit_rate"]
    assert result["deltas"]["hit_rate"] == -0.1


async def test_runner_with_scripted_retriever():
    class FakeRetriever:
        async def retrieve(self, query, *, top_k=5, threshold=0.0, filters=None):
            if "年假" in query:
                return [
                    ScoredChunk(
                        id="c1",
                        document_id="d1",
                        chunk_index=0,
                        text="错",
                        score=0.5,
                        metadata={"file_name": "other.md"},
                    ),
                    ScoredChunk(
                        id="c2",
                        document_id="d1",
                        chunk_index=1,
                        text="对",
                        score=0.4,
                        metadata={"file_name": "leave.md"},
                    ),
                ][:top_k]
            return []

    cases = load_cases(GOLDEN)[:2]
    cases[0].relevant_documents = ["leave.md"]
    report = await EvaluationRunner(FakeRetriever()).run(cases, top_k=3)
    assert report["summary"]["cases"] == 2
    assert report["per_case"][0]["metrics"] == {"hit_rate": 1.0, "recall": 1.0, "mrr": 0.5}
    assert report["per_case"][1]["metrics"] == {"hit_rate": 0.0, "recall": 0.0, "mrr": 0.0}
    assert report["summary"]["hit_rate"] == 0.5
    assert report["summary"]["avg_latency_ms"] >= 0.0


async def test_golden_dataset_against_sample_corpus():
    repository = InMemoryRepository()
    embedder = HashEmbedder()
    ingestion = IngestionService(repository=repository, embedder=embedder, chunk_size=120, chunk_overlap=20)
    for path in sorted(CORPUS.glob("*.md")):
        await ingestion.ingest_bytes(path.read_bytes(), path.name)
    retriever = VectorRetriever(embedder=embedder, vector_store=repository)
    report = await EvaluationRunner(retriever).run(load_cases(GOLDEN), top_k=10, threshold=0.0)
    assert report["summary"]["cases"] == 6
    assert report["summary"]["hit_rate"] == 1.0
    assert report["summary"]["mrr"] > 0.0
