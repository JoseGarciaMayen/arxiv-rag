from unittest.mock import MagicMock

import pytest

from app.retrieval_benchmark import (
    BM25Index,
    compare_retrievers,
    evaluate_rankings,
    reciprocal_rank_fusion,
    rerank_chunk_ids,
    stable_chunk_id,
)


def test_stable_chunk_id_uses_source_and_content_hash():
    assert stable_chunk_id("paper.pdf", "passage") == (
        "paper.pdf:0886b051075687c18a9ae5075383feb8400fbe4328c6e4bd45b77b30f1e73b54"
    )


def test_reciprocal_rank_fusion_promotes_chunks_in_both_rankings():
    assert reciprocal_rank_fusion([["a", "b"], ["b", "c"]])[0] == "b"


def test_bm25_ranks_exact_term_evidence_ahead_of_unrelated_passage():
    index = BM25Index(
        [
            {"chunk_id": "answer", "content": "HNSW uses hierarchical layers for search."},
            {"chunk_id": "other", "content": "Adam optimization estimates gradient moments."},
        ]
    )

    assert index.search("hierarchical layers HNSW", 2) == ["answer"]


def test_bm25_empty_query_returns_no_results():
    index = BM25Index([{"chunk_id": "one", "content": "A short searchable document."}])

    assert index.search("!!!", 10) == []


def test_evaluate_rankings_reports_per_question_and_macro_averages():
    questions = [
        {"query_id": "one", "question": "q1", "relevant_chunk_ids": ["b"]},
        {"query_id": "two", "question": "q2", "relevant_chunk_ids": ["x"]},
    ]
    rankings = {"q1": ["b", "a"], "q2": ["a", "x"]}

    report = evaluate_rankings(questions, lambda question: rankings[question], cutoffs=(1, 2))

    assert report["summary"]["mrr"] == pytest.approx(0.75)
    assert report["summary"]["cutoffs"]["1"]["recall"] == pytest.approx(0.5)
    assert report["summary"]["cutoffs"]["2"]["recall"] == pytest.approx(1.0)
    assert [row["query_id"] for row in report["per_query"]] == ["one", "two"]


def test_evaluate_rankings_rejects_empty_question_set():
    with pytest.raises(ValueError, match="at least one labeled question"):
        evaluate_rankings([], lambda question: [])


def test_evaluate_rankings_records_latency_per_query_and_summary():
    questions = [
        {"query_id": "one", "question": "q1", "relevant_chunk_ids": ["a"]},
        {"query_id": "two", "question": "q2", "relevant_chunk_ids": ["b"]},
    ]
    report = evaluate_rankings(questions, lambda q: ["a", "b"], cutoffs=(1,))

    assert all(
        isinstance(row["latency_ms"], float) and row["latency_ms"] >= 0
        for row in report["per_query"]
    )
    assert set(report["summary"]["latency_ms"]) == {"p50", "p95"}


def test_rerank_chunk_ids_orders_by_score_and_preserves_ties():
    reranker = MagicMock()
    reranker.predict.return_value = [0.2, 0.9, 0.9]
    contents = {"a": "text a", "b": "text b", "c": "text c"}

    result = rerank_chunk_ids("q", ["a", "b", "c"], contents, reranker)

    assert result == ["b", "c", "a"]


def test_rerank_chunk_ids_skips_model_on_empty_list():
    reranker = MagicMock()
    assert rerank_chunk_ids("q", [], {}, reranker) == []
    reranker.predict.assert_not_called()


def test_rerank_chunk_ids_raises_key_error_for_missing_chunk():
    reranker = MagicMock()
    with pytest.raises(KeyError, match="missing from benchmark corpus"):
        rerank_chunk_ids("q", ["missing"], {}, reranker)


def test_compare_retrievers_adds_rerank_methods_only_when_reranker_provided(monkeypatch):
    import app.retrieval_benchmark as rb

    corpus_rows = [
        {"chunk_id": "c1", "content": "HNSW hierarchical graph search"},
        {"chunk_id": "c2", "content": "Dense vector retrieval"},
    ]
    questions = [{"query_id": "q1", "question": "HNSW", "relevant_chunk_ids": ["c1"]}]
    monkeypatch.setattr(rb, "search_fts", lambda q, engine, top_k: ["c2", "c1"])
    monkeypatch.setattr(rb, "search_dense", lambda q, engine, embedder, top_k: ["c2", "c1"])

    without_reranker = compare_retrievers(questions, MagicMock(), MagicMock(), corpus_rows, top_k=2)
    assert not any(key.endswith("_rerank") for key in without_reranker)

    reranker = MagicMock()
    reranker.predict.return_value = [0.1, 0.9]
    with_reranker = compare_retrievers(
        questions, MagicMock(), MagicMock(), corpus_rows, top_k=2, reranker=reranker
    )
    assert {
        "dense_rerank",
        "hybrid_bm25_dense_rrf_rerank",
        "hybrid_rrf_rerank",
    }.issubset(with_reranker.keys())
    assert with_reranker["dense_rerank"]["per_query"][0]["retrieved_chunk_ids"] == ["c1", "c2"]
