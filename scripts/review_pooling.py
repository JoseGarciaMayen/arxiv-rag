"""Interactive, resumable CLI to review pooled retrieval candidates."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENT = ROOT / "benchmark" / "experiments" / "2026-12-01-rerank-50q.json"
DEFAULT_OUTPUT = ROOT / "benchmark" / "pooling-judgments.jsonl"
DEFAULT_METHODS = [
    "bm25",
    "dense",
    "hybrid_bm25_dense_rrf",
    "hybrid_bm25_dense_rrf_rerank",
    "hybrid_rrf_rerank",
]


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def build_pool(
    experiment: dict,
    queries: list[dict],
    methods: list[str],
    top_k: int,
    existing_judgments: dict[tuple[str, str], str],
) -> list[tuple[str, str, str]]:
    """Return unreviewed (query_id, question, chunk_id) triples."""
    items: list[tuple[str, str, str]] = []
    for q in queries:
        qid = q["query_id"]
        rel = set(q["relevant_chunk_ids"])
        seen: set[str] = set()
        for method in methods:
            if method not in experiment.get("methods", {}):
                continue
            per_q = next(
                (r for r in experiment["methods"][method]["per_query"] if r["query_id"] == qid),
                None,
            )
            if per_q is None:
                continue
            for cid in per_q["retrieved_chunk_ids"][:top_k]:
                if cid in seen or cid in rel or (qid, cid) in existing_judgments:
                    continue
                seen.add(cid)
                items.append((qid, q["question"], cid))
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--sync-queries",
        action="store_true",
        help="Also append newly marked relevant chunks to benchmark/queries.jsonl",
    )
    args = parser.parse_args()

    experiment = json.loads(args.experiment.read_text(encoding="utf-8"))
    queries_path = ROOT / "benchmark" / "queries.jsonl"
    queries = read_jsonl(queries_path)
    corpus = {row["chunk_id"]: row for row in read_jsonl(ROOT / "benchmark" / "corpus.jsonl")}
    judgments_list = read_jsonl(args.output)
    existing = {(row["query_id"], row["chunk_id"]): row["label"] for row in judgments_list}

    pool = build_pool(experiment, queries, DEFAULT_METHODS, args.top_k, existing)
    print(f"Pending candidates to review: {len(pool)} (already reviewed: {len(existing)})")
    if not pool:
        return

    new_positives: dict[str, list[str]] = {}
    with args.output.open("a", encoding="utf-8") as out_file:
        for idx, (qid, question, cid) in enumerate(pool, start=1):
            row = corpus.get(cid)
            if row is None:
                continue
            print("\n" + "=" * 72)
            print(f"[{idx}/{len(pool)}] {qid} | source: {row['source']}")
            print(f"Q: {question}\n")
            print(row["content"])
            print("-" * 72)
            while True:
                choice = input("Relevant? [y=yes / n=no / s=skip / q=quit]: ").strip().lower()
                if choice in {"y", "n", "s", "q"}:
                    break
            if choice == "q":
                print("Progress saved. Run again anytime to resume.")
                break
            if choice == "s":
                continue
            label = "relevant" if choice == "y" else "non_relevant"
            out_file.write(json.dumps({"query_id": qid, "chunk_id": cid, "label": label}) + "\n")
            out_file.flush()
            if choice == "y":
                new_positives.setdefault(qid, []).append(cid)

    if args.sync_queries and new_positives:
        updated = []
        for q in queries:
            extra = new_positives.get(q["query_id"], [])
            for cid in extra:
                if cid not in q["relevant_chunk_ids"]:
                    q["relevant_chunk_ids"].append(cid)
            updated.append(json.dumps(q, ensure_ascii=False))
        queries_path.write_text("\n".join(updated) + "\n", encoding="utf-8")
        print(
            f"Synced {sum(len(v) for v in new_positives.values())} new positives to queries.jsonl"
        )


if __name__ == "__main__":
    main()
