"""Run a frozen-context Groq vs DeepSeek generation benchmark on the 50-question corpus."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import make_url

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def call_with_retry(fn, max_retries: int = 5):
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            is_rate_limit = (
                getattr(exc, "status_code", None) == 429 or "RateLimit" in type(exc).__name__
            )
            if not is_rate_limit or attempt == max_retries:
                raise
            time.sleep(5 * (2**attempt))


def _usage_tokens(response) -> tuple[int | None, int | None]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None, None
    return getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None)


def main() -> None:
    from sentence_transformers import CrossEncoder, SentenceTransformer

    from app.generation_benchmark import (
        JUDGE_SYSTEM_PROMPT,
        build_judge_messages,
        citation_flags,
        parse_judge_verdict,
        strip_think,
        summarize_generation,
    )
    from app.llm_client import create_llm_client, settings_from_env
    from app.query import build_system_message
    from app.retrieval_benchmark import (
        reciprocal_rank_fusion,
        rerank_chunk_ids,
        search_dense,
        search_fts,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--database-url", required=True, help="URL for the local benchmark PostgreSQL"
    )
    parser.add_argument("--output", type=Path, required=True, help="Write JSON results here")
    parser.add_argument("--hypothesis", required=True, help="What this run is testing")
    parser.add_argument("--rationale", required=True, help="Why this comparison is useful")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N queries")
    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=1.0,
        help="Pause between LLM calls in seconds (default: 1.0)",
    )
    parser.add_argument(
        "--context-k",
        type=int,
        default=5,
        help="Number of reranked context chunks per question (default: 5)",
    )
    args = parser.parse_args()

    if make_url(args.database_url).host not in {"localhost", "127.0.0.1", "::1", "db"}:
        parser.error(
            "benchmark runner only permits a local PostgreSQL host; remote DBs are not used"
        )
    if args.output.exists():
        parser.error(f"{args.output} already exists; use a new output filename to preserve history")

    load_dotenv()
    providers = ["groq", "deepseek"]
    provider_settings = {}
    clients = {}
    for provider in providers:
        try:
            settings = settings_from_env({**os.environ, "LLM_PROVIDER": provider})
        except RuntimeError as exc:
            parser.error(f"Missing configuration for {provider}: {exc}")
        provider_settings[provider] = settings
        clients[provider] = create_llm_client(settings)

    corpus_path = ROOT / "benchmark" / "corpus.jsonl"
    manifest_path = ROOT / "benchmark" / "corpus-manifest.json"
    queries_path = ROOT / "benchmark" / "queries.jsonl"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    corpus_hash = hashlib.sha256(corpus_path.read_bytes()).hexdigest()
    if corpus_hash != manifest["corpus_sha256"]:
        parser.error("corpus.jsonl does not match corpus-manifest.json; rebuild the corpus")

    corpus_rows = read_jsonl(corpus_path)
    rows_by_id = {row["chunk_id"]: row for row in corpus_rows}
    contents = {row["chunk_id"]: row["content"] for row in corpus_rows}
    corpus_sources = {row["source"] for row in corpus_rows}
    questions = read_jsonl(queries_path)
    if args.limit is not None:
        questions = questions[: args.limit]

    embed_model_name = "all-MiniLM-L6-v2"
    reranker_model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    embedder = SentenceTransformer(embed_model_name)
    reranker = CrossEncoder(reranker_model_name)

    frozen_contexts: list[list[str]] = []
    engine = create_engine(args.database_url)
    try:
        for q in questions:
            dense_ids = search_dense(q["question"], engine, embedder, 20)
            fts_ids = search_fts(q["question"], engine, 20)
            fused_ids = reciprocal_rank_fusion([dense_ids, fts_ids])[:20]
            top_ids = rerank_chunk_ids(q["question"], fused_ids, contents, reranker)[
                : args.context_k
            ]
            frozen_contexts.append(top_ids)
    finally:
        engine.dispose()

    records: list[dict] = []
    total = len(questions)
    for idx, (q, ctx_ids) in enumerate(zip(questions, frozen_contexts, strict=True), start=1):
        print(f"[{idx}/{total}] {q['query_id']}", flush=True)
        chunks = [
            {"source": rows_by_id[cid]["source"], "content": rows_by_id[cid]["content"]}
            for cid in ctx_ids
        ]
        context_sources = {c["source"] for c in chunks}
        relevant_set = set(q["relevant_chunk_ids"])
        gen_messages = [
            {"role": "system", "content": build_system_message(chunks)},
            {"role": "user", "content": q["question"]},
        ]

        generations: dict[str, dict] = {}
        for provider in providers:
            settings = provider_settings[provider]
            client = clients[provider]
            start = time.perf_counter()
            try:
                response = call_with_retry(
                    lambda c=client, m=settings.model, msgs=gen_messages: c.chat.completions.create(
                        model=m, messages=msgs, temperature=0.2
                    )
                )
                latency_ms = round((time.perf_counter() - start) * 1000, 3)
                raw_answer = response.choices[0].message.content or ""
                answer, had_think = strip_think(raw_answer)
                prompt_tokens, completion_tokens = _usage_tokens(response)
                citations = citation_flags(answer, context_sources, corpus_sources)
                gen_entry: dict = {
                    "model": settings.model,
                    "raw_answer": raw_answer,
                    "answer": answer,
                    "had_think_block": had_think,
                    "latency_ms": latency_ms,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "error": None,
                    "citations": citations,
                    "judgments": {},
                }
            except Exception as exc:
                gen_entry = {
                    "model": settings.model,
                    "raw_answer": "",
                    "answer": "",
                    "had_think_block": False,
                    "latency_ms": None,
                    "prompt_tokens": None,
                    "completion_tokens": None,
                    "error": f"{type(exc).__name__}: {str(exc)[:200]}",
                    "citations": {},
                    "judgments": {},
                }
            if args.sleep_seconds > 0:
                time.sleep(args.sleep_seconds)

            if gen_entry["error"] is None:
                judge_messages = build_judge_messages(q["question"], chunks, gen_entry["answer"])
                for judge in providers:
                    j_settings = provider_settings[judge]
                    j_client = clients[judge]
                    try:
                        j_resp = call_with_retry(
                            lambda jc=j_client, jm=j_settings.model, jmsgs=judge_messages: (
                                jc.chat.completions.create(model=jm, messages=jmsgs, temperature=0)
                            )
                        )
                        j_raw = j_resp.choices[0].message.content or ""
                        gen_entry["judgments"][judge] = {
                            "raw": j_raw,
                            "verdict": parse_judge_verdict(j_raw),
                            "error": None,
                        }
                    except Exception as exc:
                        gen_entry["judgments"][judge] = {
                            "raw": "",
                            "verdict": None,
                            "error": f"{type(exc).__name__}: {str(exc)[:200]}",
                        }
                    if args.sleep_seconds > 0:
                        time.sleep(args.sleep_seconds)

            generations[provider] = gen_entry

        records.append(
            {
                "query_id": q["query_id"],
                "question": q["question"],
                "context_chunk_ids": ctx_ids,
                "context_has_labeled_evidence": any(cid in relevant_set for cid in ctx_ids),
                "generations": generations,
            }
        )

    report = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "source_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
        ).stdout.strip(),
        "corpus_sha256": corpus_hash,
        "questions_sha256": hashlib.sha256(queries_path.read_bytes()).hexdigest(),
        "question_count": len(questions),
        "retrieval": {
            "pipeline": "dense+fts RRF top-20 -> cross-encoder rerank",
            "embedding_model": embed_model_name,
            "reranker": reranker_model_name,
            "context_k": args.context_k,
        },
        "generation": {
            "temperature": 0.2,
            "prompt": "app.query.build_system_message",
            "models": {p: provider_settings[p].model for p in providers},
        },
        "judge": {
            "temperature": 0,
            "system_prompt_sha256": hashlib.sha256(JUDGE_SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
            "system_prompt": JUDGE_SYSTEM_PROMPT,
            "note": (
                "cross_judge = judged by the other provider; self-judgments kept for comparison"
            ),
        },
        "hypothesis": args.hypothesis,
        "rationale": args.rationale,
        "summary": summarize_generation(records, providers),
        "per_query": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    args.output.write_text(rendered, encoding="utf-8")
    print(f"Wrote generation benchmark results to {args.output}")


if __name__ == "__main__":
    main()
