"""Scoring, citation, and cross-judge helpers for generation benchmarks."""

import json
import re
from math import fsum
from pathlib import Path

from app.retrieval_benchmark import _percentile

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_OPEN_THINK_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)
_JSON_OBJECT_RE = re.compile(r"\{.*?\}", re.DOTALL)

_VALID_LABELS = {"yes", "partial", "no"}
LABEL_SCORE = {"yes": 1.0, "partial": 0.5, "no": 0.0}

JUDGE_SYSTEM_PROMPT = (
    "You are a strict evaluator of answers produced by a retrieval-augmented assistant. "
    "You receive a QUESTION, the CONTEXT passages the assistant was given, and its ANSWER. "
    "Judge only against the CONTEXT, never your own knowledge. "
    'Return only a JSON object with keys: "supported": "yes"|"partial"|"no" '
    "(yes = every factual claim is supported by the context; partial = some claims unsupported; "
    'no = main claims unsupported or contradicted), "answers_question": "yes"|"partial"|"no", '
    '"abstained": true|false (the answer states the context lacks the information), '
    '"rationale": string of at most 30 words.'
)


def strip_think(text: str) -> tuple[str, bool]:
    """Remove <think>...</think> blocks (including unclosed trailing blocks)."""
    had_think = bool(_THINK_BLOCK_RE.search(text) or _OPEN_THINK_RE.search(text))
    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _OPEN_THINK_RE.sub("", cleaned)
    return cleaned.strip(), had_think


def _source_mentions(answer_lower: str, source: str) -> bool:
    full = source.lower()
    stem = Path(source).stem.lower()
    return full in answer_lower or (bool(stem) and stem in answer_lower)


def citation_flags(
    answer: str,
    context_sources: set[str],
    corpus_sources: set[str],
) -> dict[str, bool]:
    """Check whether answer mentions any context source or any out-of-context corpus source."""
    answer_lower = answer.lower()
    outside_sources = corpus_sources - context_sources
    return {
        "cites_context_source": any(_source_mentions(answer_lower, s) for s in context_sources),
        "cites_outside_source": any(_source_mentions(answer_lower, s) for s in outside_sources),
    }


def build_judge_messages(question: str, chunks: list[dict], answer: str) -> list[dict]:
    """Build system + user messages for evaluating a generated answer against context."""
    context_block = "\n\n---\n\n".join(
        f"[Source: {chunk['source']}]\n{chunk['content']}" for chunk in chunks
    )
    user_content = f"QUESTION:\n{question}\n\nCONTEXT:\n{context_block}\n\nANSWER:\n{answer}"
    return [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def parse_judge_verdict(text: str) -> dict | None:
    """Extract and validate a judge JSON verdict from raw model output."""
    cleaned, _ = strip_think(text)
    candidates: list[str] = []
    match = _JSON_OBJECT_RE.search(cleaned)
    if match:
        candidates.append(match.group(0))
    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        span = cleaned[first_brace : last_brace + 1]
        if span not in candidates:
            candidates.append(span)

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if not isinstance(parsed, dict):
            continue
        supported = parsed.get("supported")
        answers_q = parsed.get("answers_question")
        abstained = parsed.get("abstained")
        if (
            supported in _VALID_LABELS
            and answers_q in _VALID_LABELS
            and isinstance(abstained, bool)
        ):
            return {
                "supported": supported,
                "answers_question": answers_q,
                "abstained": abstained,
                "rationale": str(parsed.get("rationale", "")),
            }
    return None


def _judge_metrics(verdicts: list[dict | None]) -> dict:
    parsed = [v for v in verdicts if v is not None]
    failures = len(verdicts) - len(parsed)
    if not parsed:
        return {
            "supported_mean": None,
            "answers_question_mean": None,
            "abstention_rate": None,
            "judge_parse_failures": failures,
        }
    n = len(parsed)
    return {
        "supported_mean": fsum(LABEL_SCORE[v["supported"]] for v in parsed) / n,
        "answers_question_mean": fsum(LABEL_SCORE[v["answers_question"]] for v in parsed) / n,
        "abstention_rate": fsum(1.0 for v in parsed if v["abstained"]) / n,
        "judge_parse_failures": failures,
    }


def summarize_generation(records: list[dict], providers: list[str]) -> dict:
    """Aggregate generation, citation, latency, and cross-judge metrics by provider."""
    summary: dict[str, dict] = {}
    for provider in providers:
        gens = [r["generations"][provider] for r in records if provider in r.get("generations", {})]
        ok_gens = [g for g in gens if not g.get("error")]
        latencies = [float(g["latency_ms"]) for g in ok_gens if g.get("latency_ms") is not None]
        prompt_tokens = sum(
            int(g["prompt_tokens"]) for g in ok_gens if g.get("prompt_tokens") is not None
        )
        completion_tokens = sum(
            int(g["completion_tokens"]) for g in ok_gens if g.get("completion_tokens") is not None
        )

        n_ok = len(ok_gens)
        by_judge: dict[str, dict] = {}
        for judge in providers:
            verdicts = [g.get("judgments", {}).get(judge, {}).get("verdict") for g in ok_gens]
            by_judge[judge] = _judge_metrics(verdicts)

        cross_verdicts: list[dict | None] = []
        for g in ok_gens:
            for judge in providers:
                if judge != provider:
                    cross_verdicts.append(g.get("judgments", {}).get(judge, {}).get("verdict"))

        # Agreement across pairs of judges on the same answer
        paired_verdicts = [
            (
                g.get("judgments", {}).get(providers[0], {}).get("verdict"),
                g.get("judgments", {}).get(providers[1], {}).get("verdict"),
            )
            for g in ok_gens
            if len(providers) >= 2
        ]
        both_parsed = [(a, b) for a, b in paired_verdicts if a is not None and b is not None]
        if both_parsed:
            agree_sup = fsum(1.0 for a, b in both_parsed if a["supported"] == b["supported"]) / len(
                both_parsed
            )
            agree_ans = fsum(
                1.0 for a, b in both_parsed if a["answers_question"] == b["answers_question"]
            ) / len(both_parsed)
        else:
            agree_sup = None
            agree_ans = None

        summary[provider] = {
            "n": len(gens),
            "errors": len(gens) - n_ok,
            "latency_ms": {
                "p50": _percentile(latencies, 50) if latencies else None,
                "p95": _percentile(latencies, 95) if latencies else None,
            },
            "tokens": {"prompt": prompt_tokens, "completion": completion_tokens},
            "cites_context_source_rate": (
                fsum(1.0 for g in ok_gens if g.get("citations", {}).get("cites_context_source"))
                / n_ok
                if n_ok
                else 0.0
            ),
            "cites_outside_source_rate": (
                fsum(1.0 for g in ok_gens if g.get("citations", {}).get("cites_outside_source"))
                / n_ok
                if n_ok
                else 0.0
            ),
            "think_block_rate": (
                fsum(1.0 for g in ok_gens if g.get("had_think_block")) / n_ok if n_ok else 0.0
            ),
            "by_judge": by_judge,
            "cross_judge": _judge_metrics(cross_verdicts),
            "judge_agreement": {
                "supported": agree_sup,
                "answers_question": agree_ans,
                "n_compared": len(both_parsed),
            },
        }
    return summary
