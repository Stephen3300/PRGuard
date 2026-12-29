from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from prguard.conversation_store import ConversationStore  # noqa: E402
from prguard.llm_judge import GeminiJudgeClient, JudgeUnavailableError  # noqa: E402


LABELS = ("full", "partial", "none", "not_assessable")


def _load_rows(path: Path) -> list[dict[str, Any]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(value, list):
        rows = value
    elif isinstance(value, dict):
        rows = value.get("predictions", value.get("samples", value.get("rows", [])))
    else:
        rows = []
    if not isinstance(rows, list):
        raise ValueError("Input must be a list or contain a predictions/samples/rows list.")
    return [row for row in rows if isinstance(row, dict)]


def _candidate_comment(row: dict[str, Any]) -> str:
    validation = row.get("validation") or {}
    findings = validation.get("findings") or []
    if findings:
        comments = [
            str(item.get("review_comment") or item.get("finding") or "").strip()
            for item in findings
            if isinstance(item, dict)
        ]
        return "\n\n".join(value for value in comments if value)[:3000]
    raw = str(row.get("model_response") or row.get("response") or row.get("candidate_response") or "").strip()
    if not raw:
        return ""
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return raw[:3000]
    if isinstance(parsed, dict):
        if parsed.get("review_comment"):
            return str(parsed["review_comment"]).strip()[:3000]
        if parsed.get("abstain_reason"):
            return str(parsed["abstain_reason"]).strip()[:1000]
        findings = parsed.get("findings") or []
        return "\n\n".join(
            str(item.get("review_comment") or item.get("finding") or "").strip()
            for item in findings
            if isinstance(item, dict)
        )[:3000]
    return raw[:3000]


def _raw_test_index(path: Path | None) -> dict[tuple[str, str, str, str], list[str]]:
    if path is None:
        return {}
    rows = json.loads(path.read_text(encoding="utf-8"))
    index: dict[tuple[str, str, str, str], list[str]] = defaultdict(list)
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict) or not row.get("code"):
            continue
        key = (
            str(row.get("repo", "")).casefold(),
            str(row.get("pr_number", "")),
            str(row.get("file_path", "")),
            str(row.get("line_number", "")),
        )
        index[key].append(str(row["code"]))
    return dict(index)


def _restore_diff(row: dict[str, Any], index: dict[tuple[str, str, str, str], list[str]]) -> str:
    validation = row.get("validation") or {}
    evidence_snippets = []
    for finding in validation.get("findings", []) or []:
        evidence = finding.get("evidence") if isinstance(finding, dict) else None
        if isinstance(evidence, dict) and evidence.get("snippet"):
            evidence_snippets.append(str(evidence["snippet"]))
    gold = row.get("gold_evidence_line") or {}
    line = row.get("weak_line_number", row.get("line_number", gold.get("line_number", "")))
    key = (
        str(row.get("repo", "")).casefold(),
        str(row.get("pr_number", "")),
        str(row.get("file_path", "")),
        str(line),
    )
    candidates = index.get(key, [])
    for snippet in evidence_snippets:
        matched = [candidate for candidate in candidates if snippet in candidate]
        if matched:
            return matched[0]
    return candidates[0] if candidates else ""


def _aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(record.get("label", "judge_error") for record in records)
    assessable = counts["full"] + counts["partial"] + counts["none"]
    total = len(records)
    covered = counts["full"] + counts["partial"]
    per_role: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        per_role[str(record.get("role_id") or "unknown")].append(record)

    def metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
        local = Counter(record.get("label", "judge_error") for record in rows)
        denominator = local["full"] + local["partial"] + local["none"]
        covered_count = local["full"] + local["partial"]
        return {
            "n": len(rows),
            "labels": {label: local[label] for label in LABELS},
            "assessable_n": denominator,
            "full_coverage_rate_assessable": round(local["full"] / denominator, 4) if denominator else None,
            "full_or_partial_coverage_rate_assessable": round(covered_count / denominator, 4) if denominator else None,
            "full_or_partial_coverage_rate_all": round(covered_count / len(rows), 4) if rows else None,
        }

    result = metrics(records)
    result["error_n"] = counts["judge_error"]
    result["cache_hit_n"] = sum(bool(record.get("cache_hit")) for record in records)
    judged = [record for record in records if record.get("label") in LABELS]
    confidences = [float(record["confidence"]) for record in judged if isinstance(record.get("confidence"), (int, float))]
    latencies = sorted(
        float(record["latency_ms"])
        for record in judged
        if isinstance(record.get("latency_ms"), (int, float))
    )
    token_totals = {
        name: sum(
            int((record.get("usage") or {}).get(name, 0))
            for record in judged
            if isinstance((record.get("usage") or {}).get(name, 0), (int, float))
        )
        for name in ("prompt_tokens", "output_tokens", "total_tokens")
    }
    result["mean_judge_confidence"] = round(sum(confidences) / len(confidences), 4) if confidences else None
    result["mean_latency_ms"] = round(sum(latencies) / len(latencies), 1) if latencies else None
    result["p95_latency_ms"] = latencies[min(len(latencies) - 1, max(0, math.ceil(len(latencies) * 0.95) - 1))] if latencies else None
    result["token_totals"] = token_totals
    result["per_role"] = {role_id: metrics(rows) for role_id, rows in sorted(per_role.items())}
    result["metric_note"] = (
        "Post-hoc Gemini reference-comment coverage proxy. Reviewer comments are not verified defect ground truth; "
        "not_assessable cases are excluded from assessable-denominator rates."
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Judge whether saved PRGuard candidate comments cover public CRC-PY reviewer issues. "
            "The evaluator never regenerates candidate responses."
        )
    )
    parser.add_argument("--input", required=True, type=Path, help="Saved predictions JSON with candidate and reference fields.")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "evaluations" / "gemini_reference_coverage.json",
    )
    parser.add_argument(
        "--raw-test",
        type=Path,
        help="Optional public CRC-PY raw test JSON to restore saved diff hunks from repo/PR/file/line metadata.",
    )
    parser.add_argument("--limit", type=int, default=50, help="Maximum saved candidates to judge; default 50.")
    parser.add_argument(
        "--request-interval-seconds",
        type=float,
        default=6.0,
        help="Minimum pause after each uncached API response; protects per-project RPM limits.",
    )
    parser.add_argument(
        "--rate-limit-retries",
        type=int,
        default=1,
        help="Bounded retry count for HTTP 429/503; errors are recorded if still unavailable.",
    )
    parser.add_argument(
        "--retry-base-seconds",
        type=float,
        default=30.0,
        help="Initial exponential backoff for 429/503 responses; maximum delay is 120 seconds.",
    )
    parser.add_argument(
        "--allow-public-or-sanitized-content",
        action="store_true",
        help="Acknowledge that diffs, candidates, and reviewer references will be sent to Google Gemini.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect saved-record completeness without loading a key or calling Google.",
    )
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be at least 1.")
    if args.request_interval_seconds < 0:
        parser.error("--request-interval-seconds cannot be negative.")
    if not 0 <= args.rate_limit_retries <= 3:
        parser.error("--rate-limit-retries must be between 0 and 3.")
    if args.retry_base_seconds < 1:
        parser.error("--retry-base-seconds must be at least 1.")
    input_path = args.input.expanduser().resolve()
    if not input_path.is_file():
        parser.error(f"Input file does not exist: {input_path}")
    rows = _load_rows(input_path)[: args.limit]
    raw_test_path = args.raw_test.expanduser().resolve() if args.raw_test else None
    if raw_test_path is not None and not raw_test_path.is_file():
        parser.error(f"Raw test file does not exist: {raw_test_path}")
    raw_index = _raw_test_index(raw_test_path)
    for row in rows:
        if not (row.get("submitted_diff") or row.get("diff") or row.get("held_out_diff_prompt")) and raw_index:
            restored = _restore_diff(row, raw_index)
            if restored:
                row["_restored_diff"] = restored
    if args.dry_run:
        summary = {
            "records": len(rows),
            "with_candidate": sum(bool(_candidate_comment(row)) for row in rows),
            "with_reference_comment": sum(bool(row.get("human_reference_comment") or row.get("reference_comment")) for row in rows),
            "with_diff": sum(bool(row.get("submitted_diff") or row.get("diff") or row.get("held_out_diff_prompt") or row.get("_restored_diff")) for row in rows),
            "restored_diff_count": sum(bool(row.get("_restored_diff")) for row in rows),
            "with_validation": sum(bool(row.get("validation")) for row in rows),
            "candidate_generation_repeated": False,
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    if not args.allow_public_or_sanitized_content:
        parser.error("Pass --allow-public-or-sanitized-content only for public or approved sanitized samples.")
    judge = GeminiJudgeClient.from_env()
    if judge is None:
        parser.error("Gemini Judge is not configured. Set a rotated GEMINI_API_KEY and PRGUARD_JUDGE_ENABLED=1 in .env or the process environment.")

    cache = ConversationStore(ROOT / "outputs" / "evaluations" / "gemini_judge_cache.sqlite3")
    records: list[dict[str, Any]] = []
    for index, row in enumerate(rows, 1):
        candidate = _candidate_comment(row)
        reference = str(row.get("human_reference_comment") or row.get("reference_comment") or "").strip()
        validation = row.get("validation") or {}
        candidate_abstained = (
            validation.get("status") == "abstained"
            or str(row.get("quality_status", "")).startswith("abstained")
            or not candidate
        )
        payload = {
            "role_id": str(row.get("role_id") or "unknown"),
            "issue": str(row.get("issue") or "")[:2000],
            "diff": str(row.get("submitted_diff") or row.get("diff") or row.get("held_out_diff_prompt") or row.get("_restored_diff") or "")[:9000],
            "candidate_comment": candidate[:3000],
            "candidate_abstained": candidate_abstained,
            "candidate_evidence_gate_status": str(validation.get("status") or "missing"),
            "reference_comment": reference[:3000],
            "evaluation_context_scope": (
                "saved_full_diff" if row.get("submitted_diff") or row.get("diff") or row.get("held_out_diff_prompt")
                else "reconstructed_crc_py_diff_hunk" if row.get("_restored_diff")
                else "missing_diff"
            ),
            "evaluation_only_warning": (
                "This reference is available only to this post-generation evaluator and was not supplied to candidate generation."
            ),
        }
        record: dict[str, Any] = {
            "case_id": row.get("case_id", row.get("pr_number", str(index))),
            "repo": row.get("repo", ""),
            "pr_number": row.get("pr_number", ""),
            "role_id": payload["role_id"],
            "evidence_gate_status": payload["candidate_evidence_gate_status"],
            "candidate_abstained": candidate_abstained,
            "evaluation_context_scope": payload["evaluation_context_scope"],
        }
        if not reference:
            record.update({"label": "judge_error", "error": "missing_reference_comment"})
            records.append(record)
            continue
        for attempt in range(args.rate_limit_retries + 1):
            try:
                result = judge.evaluate_reference_coverage(payload, cache_store=cache)
                decision = result["decision"]
                record.update({
                    "label": decision["label"],
                    "confidence": decision["confidence"],
                    "reference_issue_summary": decision["reference_issue_summary"],
                    "candidate_issue_summary": decision["candidate_issue_summary"],
                    "rationale": decision["rationale"],
                    "judge_model": result["model"],
                    "cache_hit": result["cache_hit"],
                    "latency_ms": result.get("latency_ms"),
                    "usage": result.get("usage", {}),
                    "api_attempts": attempt + 1,
                })
                if not result.get("cache_hit") and args.request_interval_seconds:
                    time.sleep(args.request_interval_seconds)
                break
            except JudgeUnavailableError as exc:
                retryable = "HTTP 429" in str(exc) or "HTTP 503" in str(exc)
                if retryable and attempt < args.rate_limit_retries:
                    delay = min(120.0, args.retry_base_seconds * (2 ** attempt))
                    record["retry_count"] = attempt + 1
                    print(
                        f"Rate limit/service busy for {record['role_id']} {record.get('repo', '')}#{record.get('pr_number', '')}; "
                        f"waiting {delay:g}s before bounded retry.",
                        flush=True,
                    )
                    time.sleep(delay)
                    continue
                record.update({"label": "judge_error", "error": str(exc), "api_attempts": attempt + 1})
                break
        records.append(record)
        print(f"Judged {index}/{len(rows)}: {record['role_id']} {record.get('repo', '')}#{record.get('pr_number', '')} -> {record['label']}", flush=True)

    report = {
        "benchmark": "CRC-PY saved-candidate reference-comment coverage",
        "judge_provider": "Google Gemini API",
        "judge_model": judge.model,
        "candidate_generation_repeated": False,
        "reference_sent_to_candidate_generator": False,
        "semantic_accuracy_claimed": False,
        "summary": _aggregate(records),
        "records": records,
    }
    output_path = args.output.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"summary": report["summary"], "output": str(output_path)}, ensure_ascii=False, indent=2))
    return 1 if report["summary"]["error_n"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
