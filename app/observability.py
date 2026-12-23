import json
import logging
import math
import os
import re
import threading
import time
import uuid
from collections import deque
from datetime import UTC, datetime

_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_EXTRA_FIELDS = ("request_id", "method", "path", "status_code", "latency_ms", "error")


def sanitize_request_id(raw: str | None) -> str:
    if raw and _REQUEST_ID_RE.match(raw):
        return raw
    return uuid.uuid4().hex[:12]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 3)


class JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for field in _EXTRA_FIELDS:
            value = getattr(record, field, None)
            if value is not None:
                payload[field] = value
        if record.exc_info and record.exc_info[0] is not None:
            payload["exc_type"] = record.exc_info[0].__name__
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: str | None = None) -> logging.Logger:
    logger = logging.getLogger("arxiv_rag")
    raw_level = (level or os.getenv("LOG_LEVEL", "INFO")).strip().upper()
    resolved = getattr(logging, raw_level, logging.INFO)
    logger.setLevel(resolved if isinstance(resolved, int) else logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter())
        logger.addHandler(handler)
    return logger


class MetricsRegistry:
    def __init__(self, max_samples: int = 500) -> None:
        self._max_samples = max_samples
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._started_at = time.monotonic()
            self._requests_total = 0
            self._errors_total = 0
            self._client_errors_total = 0
            self._latencies: deque[float] = deque(maxlen=self._max_samples)
            self._routes: dict[str, dict] = {}

    def record(self, route: str, status_code: int, latency_ms: float) -> None:
        rounded = round(latency_ms, 3)
        with self._lock:
            self._requests_total += 1
            if status_code >= 500:
                self._errors_total += 1
            elif 400 <= status_code < 500:
                self._client_errors_total += 1
            self._latencies.append(rounded)

            bucket = self._routes.get(route)
            if bucket is None:
                bucket = {
                    "requests": 0,
                    "errors": 0,
                    "client_errors": 0,
                    "latencies": deque(maxlen=self._max_samples),
                }
                self._routes[route] = bucket
            bucket["requests"] += 1
            if status_code >= 500:
                bucket["errors"] += 1
            elif 400 <= status_code < 500:
                bucket["client_errors"] += 1
            bucket["latencies"].append(rounded)

    def snapshot(self) -> dict:
        with self._lock:
            all_latencies = list(self._latencies)
            routes = {
                route: {
                    "requests": data["requests"],
                    "errors": data["errors"],
                    "client_errors": data["client_errors"],
                    "latency_ms": {
                        "p50": _percentile(list(data["latencies"]), 50),
                        "p95": _percentile(list(data["latencies"]), 95),
                    },
                }
                for route, data in sorted(self._routes.items())
            }
            return {
                "uptime_seconds": round(time.monotonic() - self._started_at, 3),
                "requests_total": self._requests_total,
                "errors_total": self._errors_total,
                "client_errors_total": self._client_errors_total,
                "latency_ms": {
                    "p50": _percentile(all_latencies, 50),
                    "p95": _percentile(all_latencies, 95),
                },
                "routes": routes,
            }
