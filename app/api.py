import json
import os
import tempfile
import time
from contextlib import asynccontextmanager
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from sqlalchemy import create_engine, text

from app.ingest import chunk_text, clean_text, embed_and_store, extract_text, setup_db
from app.observability import MetricsRegistry, configure_logging, sanitize_request_id
from app.query import query, stream_query

load_dotenv()

MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", 50 * 1024 * 1024))
UPLOAD_CHUNK_SIZE = 1024 * 1024

logger = configure_logging()
metrics = MetricsRegistry()

db_url = os.getenv("DATABASE_URL")
if not db_url:
    raise RuntimeError("DATABASE_URL environment variable is not set")
engine = create_engine(db_url)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    setup_db(engine)
    yield


limiter = Limiter(key_func=get_remote_address)
app = FastAPI(title="ArXiv RAG API", lifespan=lifespan)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


@app.middleware("http")
async def observability_middleware(request: Request, call_next):
    request_id = sanitize_request_id(request.headers.get("x-request-id"))
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception as exc:
        latency_ms = round((time.perf_counter() - start) * 1000, 3)
        route = request.scope.get("route")
        route_path = getattr(route, "path", None) or request.url.path
        if route_path != "/metrics":
            metrics.record(route_path, 500, latency_ms)
            logger.error(
                "request_failed",
                extra={
                    "request_id": request_id,
                    "method": request.method,
                    "path": route_path,
                    "status_code": 500,
                    "latency_ms": latency_ms,
                    "error": type(exc).__name__,
                },
            )
        raise

    latency_ms = round((time.perf_counter() - start) * 1000, 3)
    route = request.scope.get("route")
    route_path = getattr(route, "path", None) or request.url.path
    response.headers["X-Request-ID"] = request_id
    if route_path != "/metrics":
        metrics.record(route_path, response.status_code, latency_ms)
        logger.info(
            "request_completed",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": route_path,
                "status_code": response.status_code,
                "latency_ms": latency_ms,
            },
        )
    return response


MAX_HISTORY_MESSAGES = 20
MAX_MESSAGE_CHARS = 4000
MAX_HISTORY_CHARS = 12000


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=MAX_MESSAGE_CHARS)

    @field_validator("content")
    @classmethod
    def content_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message content cannot be blank")
        return value


class QueryRequest(BaseModel):
    question: str = Field(..., max_length=MAX_MESSAGE_CHARS)
    history: list[HistoryMessage] = Field(default_factory=list, max_length=MAX_HISTORY_MESSAGES)

    @field_validator("history")
    @classmethod
    def history_total_chars_within_limit(cls, value: list[HistoryMessage]) -> list[HistoryMessage]:
        if sum(len(m.content) for m in value) > MAX_HISTORY_CHARS:
            raise ValueError(f"Total history length exceeds {MAX_HISTORY_CHARS} characters")
        return value


class QueryResponse(BaseModel):
    answer: str


@app.post("/upload")
@limiter.limit("10/minute")
async def upload_pdf(request: Request, file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only accepts pdf")

    total_bytes = 0
    header = b""
    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp_path = tmp.name
            while chunk := await file.read(UPLOAD_CHUNK_SIZE):
                if len(header) < 5:
                    header += chunk[: 5 - len(header)]
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="File too large")
                tmp.write(chunk)

        if not header.startswith(b"%PDF-"):
            raise HTTPException(status_code=400, detail="Invalid PDF file")

        raw_text = extract_text(tmp_path)
        chunks = chunk_text(clean_text(raw_text))
        stored = embed_and_store(chunks, source=file.filename, engine=engine)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

    return {"message": "Ingest completed", "chunks": stored}


@app.post("/query", response_model=QueryResponse)
@limiter.limit("30/minute")
async def query_endpoint(request: Request, body: QueryRequest):
    if not body.question.strip():
        raise HTTPException(status_code=400, detail="Question can't be empty")

    history_dicts = [m.model_dump() for m in body.history]
    answer = query(body.question, engine, history_dicts)
    return QueryResponse(answer=answer)


@app.post("/query/stream")
@limiter.limit("30/minute")
async def query_stream(request: Request, body: QueryRequest):
    if not body.question.strip():
        raise HTTPException(status_code=400, detail="Question can't be empty")

    history_dicts = [m.model_dump() for m in body.history]

    async def generate():
        stream = stream_query(body.question, engine, history_dicts)
        try:
            for token in stream:
                if await request.is_disconnected():
                    return
                yield f"data: {json.dumps({'content': token})}\n\n"
            yield "data: [DONE]\n\n"
        finally:
            stream.close()

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.get("/health")
async def health():
    return {"status": "ok", "model": "all-MiniLM-L6-v2"}


@app.get("/ready")
async def ready():
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:
        logger.warning("readiness_check_failed", extra={"error": type(exc).__name__})
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "database": "error"},
        )
    provider = os.getenv("LLM_PROVIDER", "groq").strip().lower() or "groq"
    return {"status": "ready", "database": "ok", "provider": provider}


@app.get("/metrics")
async def get_metrics():
    return metrics.snapshot()


@app.get("/documents")
async def list_documents():
    with engine.connect() as conn:
        result = conn.execute(
            text("SELECT source, COUNT(*) as chunks FROM chunks GROUP BY source ORDER BY source")
        )
        docs = [{"name": row.source, "chunks": row.chunks} for row in result]
    return {"documents": docs}


@app.delete("/document/{filename}")
async def delete_document(filename: str):
    with engine.connect() as conn:
        result = conn.execute(
            text("DELETE FROM chunks WHERE source = :source"), {"source": filename}
        )
        conn.commit()
    if result.rowcount == 0:
        raise HTTPException(status_code=404, detail=f"{filename} not found")
    return {"message": f"{filename} deleted"}
