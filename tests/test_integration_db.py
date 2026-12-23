import os
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from app.ingest import embed_and_store, setup_db
from app.query import search_chunks, search_chunks_bm25, search_chunks_dense

INTEGRATION_DATABASE_URL = os.getenv("INTEGRATION_DATABASE_URL")

pytestmark = pytest.mark.skipif(
    not INTEGRATION_DATABASE_URL,
    reason="Set INTEGRATION_DATABASE_URL to run pgvector integration tests",
)

TRANSFORMER_CHUNK = (
    "The Transformer architecture relies entirely on multi-head self-attention mechanisms "
    "to model global dependencies between input and output sequences without recurrence "
    "or convolution."
)
TRANSFORMER_UPDATED_CHUNK = (
    "Updated Transformer paper notes explaining scaled dot-product attention, softmax "
    "normalization, and positional encoding strategies for sequence modeling tasks across "
    "academic benchmarks."
)
ADAM_CHUNK = (
    "The Adam optimization algorithm computes adaptive learning rates using exponential "
    "moving averages of first and second gradient moments with explicit bias correction "
    "during early iterations."
)
HNSW_CHUNK = (
    "Hierarchical Navigable Small World graphs organize database vectors across multiple "
    "nested graph layers so approximate nearest neighbor search converges logarithmically "
    "with high recall."
)

_TOPIC_KEYWORDS = {
    0: ("transformer", "attention", "softmax", "multi-head"),
    1: ("adam", "moment", "bias", "gradient"),
    2: ("hnsw", "graph", "neighbor", "layer"),
}


def _topic_vector(content: str) -> np.ndarray:
    lowered = content.lower()
    vec = np.zeros(384, dtype=np.float32)
    for dim, keywords in _TOPIC_KEYWORDS.items():
        score = sum(lowered.count(kw) for kw in keywords)
        if score:
            vec[dim] = float(score)
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        vec[3] = 1.0
        return vec
    return vec / norm


def _fake_encode(inputs, **_kwargs):
    if isinstance(inputs, str):
        return _topic_vector(inputs)
    return np.vstack([_topic_vector(item) for item in inputs])


def _fake_predict(pairs):
    return np.array(
        [float(np.dot(_topic_vector(q), _topic_vector(doc))) for q, doc in pairs],
        dtype=np.float32,
    )


@pytest.fixture
def pg_engine():
    engine = create_engine(INTEGRATION_DATABASE_URL)
    setup_db(engine)
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE TABLE chunks"))
    try:
        yield engine
    finally:
        with engine.begin() as conn:
            conn.execute(text("TRUNCATE TABLE chunks"))
        engine.dispose()


@pytest.fixture
def deterministic_models(monkeypatch):
    import app.models as models_module
    import app.query as query_module

    monkeypatch.setattr(models_module.EMBED_MODEL, "encode", _fake_encode)
    monkeypatch.setattr(query_module.EMBED_MODEL, "encode", _fake_encode)
    monkeypatch.setattr(query_module.RERANK_MODEL, "predict", _fake_predict)


def test_setup_db_and_ingest_replace_atomicity(pg_engine, deterministic_models):
    import app.models as models_module

    assert embed_and_store([TRANSFORMER_CHUNK], source="transformer.pdf", engine=pg_engine) == 1
    assert (
        embed_and_store([TRANSFORMER_UPDATED_CHUNK], source="transformer.pdf", engine=pg_engine)
        == 1
    )

    with pg_engine.connect() as conn:
        rows = conn.execute(
            text("SELECT content FROM chunks WHERE source = :s"),
            {"s": "transformer.pdf"},
        ).fetchall()
    assert [row[0] for row in rows] == [TRANSFORMER_UPDATED_CHUNK]

    def _boom(_texts, **_kwargs):
        raise RuntimeError("embedding failure")

    with patch.object(models_module.EMBED_MODEL, "encode", side_effect=_boom):
        with pytest.raises(RuntimeError, match="embedding failure"):
            embed_and_store([ADAM_CHUNK], source="transformer.pdf", engine=pg_engine)

    with pg_engine.connect() as conn:
        rows = conn.execute(
            text("SELECT content FROM chunks WHERE source = :s"),
            {"s": "transformer.pdf"},
        ).fetchall()
    assert [row[0] for row in rows] == [TRANSFORMER_UPDATED_CHUNK]


def test_dense_bm25_and_hybrid_search_end_to_end(pg_engine, deterministic_models):
    embed_and_store([TRANSFORMER_CHUNK], source="transformer.pdf", engine=pg_engine)
    embed_and_store([ADAM_CHUNK], source="adam.pdf", engine=pg_engine)
    embed_and_store([HNSW_CHUNK], source="hnsw.pdf", engine=pg_engine)

    query = "How does Adam bias correction handle gradient moments?"
    assert search_chunks_dense(query, pg_engine, top_k=3)[0]["source"] == "adam.pdf"
    assert search_chunks_bm25(query, pg_engine, top_k=3)[0]["source"] == "adam.pdf"
    assert search_chunks(query, pg_engine, top_k=3)[0]["source"] == "adam.pdf"


def test_api_ready_documents_and_delete_against_real_db(pg_engine, deterministic_models):
    import app.api as api_module

    embed_and_store([TRANSFORMER_CHUNK], source="transformer.pdf", engine=pg_engine)
    embed_and_store([HNSW_CHUNK], source="hnsw.pdf", engine=pg_engine)

    with patch.object(api_module, "engine", pg_engine):
        with TestClient(api_module.app) as client:
            ready = client.get("/ready")
            assert ready.status_code == 200
            assert ready.json()["database"] == "ok"

            docs = client.get("/documents")
            assert docs.status_code == 200
            assert docs.json() == {
                "documents": [
                    {"name": "hnsw.pdf", "chunks": 1},
                    {"name": "transformer.pdf", "chunks": 1},
                ]
            }

            deleted = client.delete("/document/hnsw.pdf")
            assert deleted.status_code == 200

            missing = client.delete("/document/hnsw.pdf")
            assert missing.status_code == 404
