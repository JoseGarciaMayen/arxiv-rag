import json
import logging
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.observability import JsonLogFormatter, MetricsRegistry, sanitize_request_id


def test_sanitize_request_id_passthrough_and_fallback():
    assert sanitize_request_id("req-123.abc_9") == "req-123.abc_9"
    for invalid in (None, "", "bad id", "abc\ndef", "x" * 65, "a/b"):
        generated = sanitize_request_id(invalid)
        assert len(generated) == 12
        assert generated.isalnum()


def test_json_log_formatter_emits_valid_json_with_fields():
    formatter = JsonLogFormatter()
    record = logging.LogRecord(
        name="arxiv_rag",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="request_completed",
        args=(),
        exc_info=None,
    )
    record.request_id = "req-1"
    record.method = "GET"
    record.path = "/health"
    record.status_code = 200
    record.latency_ms = 1.234

    parsed = json.loads(formatter.format(record))
    assert parsed["level"] == "INFO"
    assert parsed["logger"] == "arxiv_rag"
    assert parsed["message"] == "request_completed"
    assert parsed["request_id"] == "req-1"
    assert parsed["status_code"] == 200
    assert parsed["latency_ms"] == 1.234
    assert "timestamp" in parsed
    assert "error" not in parsed


def test_metrics_registry_tracks_counts_percentiles_and_reset():
    registry = MetricsRegistry(max_samples=10)
    registry.record("/health", 200, 1.0)
    registry.record("/query", 200, 10.0)
    registry.record("/query", 400, 20.0)
    registry.record("/query", 500, 30.0)

    snap = registry.snapshot()
    assert snap["requests_total"] == 4
    assert snap["client_errors_total"] == 1
    assert snap["errors_total"] == 1
    assert snap["latency_ms"] == {"p50": 10.0, "p95": 30.0}
    assert snap["routes"]["/query"]["requests"] == 3
    assert snap["routes"]["/query"]["client_errors"] == 1
    assert snap["routes"]["/query"]["errors"] == 1

    registry.reset()
    empty = registry.snapshot()
    assert empty["requests_total"] == 0
    assert empty["routes"] == {}
    assert empty["latency_ms"] == {"p50": 0.0, "p95": 0.0}


@pytest.fixture
def client():
    import app.api as api_module

    api_module.metrics.reset()
    with patch("app.api.setup_db"):
        with TestClient(api_module.app) as c:
            yield c


def _mock_engine_connect(side_effect=None):
    mock_conn = MagicMock()
    cm = MagicMock()
    if side_effect is not None:
        cm.__enter__ = MagicMock(side_effect=side_effect)
    else:
        cm.__enter__ = MagicMock(return_value=mock_conn)
    cm.__exit__ = MagicMock(return_value=False)
    return cm, mock_conn


class TestObservabilityEndpoints:
    def test_health_generates_echoes_and_sanitizes_request_id(self, client):
        r1 = client.get("/health")
        assert r1.status_code == 200
        assert len(r1.headers["X-Request-ID"]) == 12

        r2 = client.get("/health", headers={"X-Request-ID": "trace-42"})
        assert r2.status_code == 200
        assert r2.headers["X-Request-ID"] == "trace-42"

        r3 = client.get("/health", headers={"X-Request-ID": "bad id with spaces"})
        assert r3.status_code == 200
        assert r3.headers["X-Request-ID"] != "bad id with spaces"
        assert len(r3.headers["X-Request-ID"]) == 12

    def test_ready_returns_200_when_db_ok(self, client, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "deepseek")
        cm, mock_conn = _mock_engine_connect()
        with patch("app.api.engine") as mock_engine:
            mock_engine.connect.return_value = cm
            res = client.get("/ready")

        assert res.status_code == 200
        assert res.json() == {"status": "ready", "database": "ok", "provider": "deepseek"}
        mock_conn.execute.assert_called_once()

    def test_ready_returns_503_without_leaking_secret(self, client):
        cm, _ = _mock_engine_connect(side_effect=RuntimeError("secret://user:pass@host"))
        with patch("app.api.engine") as mock_engine:
            mock_engine.connect.return_value = cm
            res = client.get("/ready")

        assert res.status_code == 503
        assert res.json() == {"status": "not_ready", "database": "error"}
        assert "secret" not in res.text
        assert "pass" not in res.text

    def test_metrics_uses_route_templates_and_excludes_self(self, client):
        client.get("/health")
        client.post("/query", json={"question": "   "})
        cm, _ = _mock_engine_connect()
        with patch("app.api.engine") as mock_engine:
            mock_engine.connect.return_value = cm
            client.delete("/document/secret_paper.pdf")

        m1 = client.get("/metrics")
        m2 = client.get("/metrics")
        assert m1.status_code == 200
        data = m1.json()
        assert data["requests_total"] == 3
        assert data["client_errors_total"] == 1
        assert data["errors_total"] == 0
        assert "/health" in data["routes"]
        assert "/query" in data["routes"]
        assert "/document/{filename}" in data["routes"]
        assert "/document/secret_paper.pdf" not in data["routes"]
        assert m2.json()["requests_total"] == 3
