from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prguard.data import PROCESSED_DIR, read_jsonl  # noqa: E402
from prguard.retrieval import retrieve_similar_comments  # noqa: E402
from prguard.roles import ROLES  # noqa: E402


DEFAULT_OUTPUT = ROOT / "outputs" / "evaluations" / "retrieval_proxies_latest.json"


def _normalized_comment(row: dict[str, Any]) -> str:
    source = row.get("source") or {}
    comment = str(source.get("review_comment") or "")
    return re.sub(r"\s+", " ", comment).strip().casefold()


def _repo_pr(row: dict[str, Any]) -> tuple[str, str]:
    source = row.get("source") or {}
    return str(source.get("repo", "")).casefold(), str(source.get("pr_number", ""))


def _score_ranker(
    *,
    ranker: str,
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    top_k: int,
    embedding_model_path: str | None = None,
) -> dict[str, Any]:
    train_by_role_comment: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in train_rows:
        role_id = str(row.get("role_id", ""))
        normalized = _normalized_comment(row)
        comment_id = str((row.get("source") or {}).get("comment_id", ""))
        if role_id and normalized and comment_id:
            train_by_role_comment[(role_id, normalized)].add(comment_id)

    positive_queries = 0
    hits = 0
    total_recall = 0.0
    reciprocal_ranks: list[float] = []
    for test_row in test_rows:
        role_id = str(test_row.get("role_id", ""))
        normalized = _normalized_comment(test_row)
        target_pr = _repo_pr(test_row)
        expected = train_by_role_comment.get((role_id, normalized), set())
        if not expected or not normalized:
            continue
        # Exclude a same-PR exact match if a malformed split or duplicate is present.
        expected = {
            comment_id for comment_id in expected
            if all(_repo_pr(row) != target_pr or str((row.get("source") or {}).get("comment_id", "")) != comment_id
                   for row in train_rows)
        }
        if not expected:
            continue
        role = next((item for item in ROLES if item.role_id == role_id), None)
        if role is None:
            continue
        query = str(test_row.get("messages", [{}, {}, {}])[1].get("content", ""))
        retrieved = retrieve_similar_comments(
            role,
            query,
            top_k=top_k,
            rows=train_rows,
            ranker=ranker,
            embedding_model_path=embedding_model_path,
        )
        retrieved_ids = [str(item.get("comment_id", "")) for item in retrieved]
        relevant_ranks = [index for index, comment_id in enumerate(retrieved_ids, 1) if comment_id in expected]
        positive_queries += 1
        if relevant_ranks:
            hits += 1
            total_recall += len(set(retrieved_ids) & expected) / len(expected)
            reciprocal_ranks.append(1.0 / relevant_ranks[0])
        else:
            reciprocal_ranks.append(0.0)

    return {
        "ranker": ranker,
        "k": top_k,
        "exact_comment_positive_queries": positive_queries,
        "hit_rate_at_k": hits / positive_queries if positive_queries else None,
        "exact_comment_recall_at_k": total_recall / positive_queries if positive_queries else None,
        "mrr_at_k": sum(reciprocal_ranks) / positive_queries if positive_queries else None,
        "interpretation": (
            "Exact normalized reviewer-comment duplicates are weak relevance labels. "
            "These metrics do not measure semantic relevance or full defect recall."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare sparse and optional local hybrid retrieval on exact-comment duplicate proxies."
    )
    parser.add_argument("--train", type=Path, default=PROCESSED_DIR / "train.jsonl")
    parser.add_argument("--test", type=Path, default=PROCESSED_DIR / "test.jsonl")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--train-limit", type=int, default=0, help="0 loads all runtime train rows.")
    parser.add_argument("--test-limit", type=int, default=0, help="0 loads all internal test rows.")
    parser.add_argument(
        "--rankers",
        nargs="+",
        choices=("overlap", "bm25", "dense", "hybrid"),
        default=("overlap", "bm25"),
        help="Rankers to compare. dense/hybrid require a pre-downloaded local embedding model.",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default=None,
        help="Local Transformers model directory for dense/hybrid retrieval; no network download is attempted.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be at least 1.")
    embedding_model_path = args.embedding_model or os.getenv("PRGUARD_EMBEDDING_MODEL") or None
    if any(ranker in {"dense", "hybrid"} for ranker in args.rankers) and not embedding_model_path:
        parser.error("dense/hybrid rankers require --embedding-model or PRGUARD_EMBEDDING_MODEL pointing to local weights.")

    train_rows = read_jsonl(args.train, limit=args.train_limit or None)
    test_rows = read_jsonl(args.test, limit=args.test_limit or None)
    if not train_rows or not test_rows:
        parser.error("Runtime train/test retrieval rows are missing; prepare the public CRC-PY dataset first.")
    report = {
        "suite": "prguard_retrieval_exact_comment_proxy_v2",
        "train_rows": len(train_rows),
        "test_rows": len(test_rows),
        "ranker_set": list(args.rankers),
        "embedding_model": Path(embedding_model_path).name if embedding_model_path else None,
        "results": [
            _score_ranker(
                ranker=ranker,
                train_rows=train_rows,
                test_rows=test_rows,
                top_k=args.top_k,
                embedding_model_path=embedding_model_path,
            )
            for ranker in args.rankers
        ],
        "labels": "Exact normalized duplicate reviewer comments are weak proxy relevance labels only.",
        "semantic_recall_claimed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"report={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
