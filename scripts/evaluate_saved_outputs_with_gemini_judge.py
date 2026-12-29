from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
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
from prguard.llm_judge import (  # noqa: E402
    JUDGE_PROMPT_VERSION,
    GeminiJudgeClient,
    JudgeUnavailableError,
    _fingerprint,
)
from prguard.roles import role_by_id  # noqa: E402


def _load_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix.casefold() == ".jsonl":
        rows: list[dict[str, Any]] = []
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected a JSON object on line {line_number}.")
            rows.append(value)
        return rows
    value = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(value, list):
        return [row for row in value if isinstance(row, dict)]
    if isinstance(value, dict):
        for key in ("predictions", "samples", "cases", "rows"):
            rows = value.get(key)
            if isinstance(rows, list):
                return [row for row in rows if isinstance(row, dict)]
    raise ValueError("Input JSON must be a list or contain predictions/samples/cases/rows.")


def _candidate_response(row: dict[str, Any]) -> str:
    for key in ("model_response", "model_prediction", "response", "candidate_response"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _candidate_context(row: dict[str, Any]) -> tuple[str, str]:
    for key in ("diff", "held_out_diff_prompt", "diff_prompt", "user_prompt"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip(), "full_saved_diff_or_prompt"
    validation = row.get("validation") or {}
    for finding in validation.get("findings", []):
        evidence = finding.get("evidence")
        if isinstance(evidence, dict) and evidence.get("snippet"):
            return (
                "LIMITED CONTEXT: the archived prediction did not retain the full diff. "
                "Only the exact selected changed-line excerpt is available:\n"
                + str(evidence["snippet"]),
                "selected_changed_line_only",
            )
    return "", "missing"


def _retryable_status(error: Exception) -> int | None:
    """Only inspect sanitized JudgeUnavailableError text; never raw provider bodies."""
    match = re.search(r"\bHTTP\s+(429|503)\b", str(error))
    return int(match.group(1)) if match else None


def _wait_for_request_slot(delay_seconds: float, last_request_at: float | None) -> float:
    if last_request_at is None or delay_seconds <= 0:
        return 0.0
    return max(0.0, delay_seconds - (time.monotonic() - last_request_at))


def _raw_test_index(path: Path | None) -> dict[tuple[str, str, str, str], list[str]]:
    if path is None:
        return {}
    rows = json.loads(path.read_text(encoding="utf-8"))
    index: dict[tuple[str, str, str, str], list[str]] = {}
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict) or not row.get("code"):
            continue
        key = (
            str(row.get("repo", "")).casefold(),
            str(row.get("pr_number", "")),
            str(row.get("file_path", "")),
            str(row.get("line_number", "")),
        )
        index.setdefault(key, []).append(str(row["code"]))
    return index


def _context_from_raw_test(row: dict[str, Any], index: dict[tuple[str, str, str, str], list[str]]) -> str:
    validation = row.get("validation") or {}
    evidence_snippet = ""
    for finding in validation.get("findings", []):
        evidence = finding.get("evidence")
        if isinstance(evidence, dict):
            evidence_snippet = str(evidence.get("snippet", ""))
            break
    gold = row.get("gold_evidence_line") or {}
    line = row.get("weak_line_number", row.get("line_number", gold.get("line_number", "")))
    key = (
        str(row.get("repo", "")).casefold(),
        str(row.get("pr_number", "")),
        str(row.get("file_path", "")),
        str(line),
    )
    candidates = index.get(key, [])
    if evidence_snippet:
        matched = [candidate for candidate in candidates if evidence_snippet in candidate]
        if matched:
            return matched[0]
    return candidates[0] if candidates else ""


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Replay Gemini Judge over saved candidate outputs. This does not regenerate role responses "
            "and never sends saved reviewer-reference comments to Gemini."
        )
    )
    parser.add_argument("--input", required=True, type=Path, help="Existing JSON/JSONL predictions.")
    parser.add_argument(
        "--raw-test",
        type=Path,
        help="Optional public CRC-PY raw test JSON to restore diff hunks omitted from saved predictions.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "evaluations" / "gemini_judge_shadow.jsonl",
    )
    parser.add_argument("--limit", type=int, default=10, help="Maximum candidate rows to evaluate; default 10.")
    parser.add_argument(
        "--request-delay-seconds",
        type=float,
        default=4.0,
        help="Minimum start-to-start interval for uncached API requests; set 0 to disable pacing.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Retry 429/503 responses this many times at most; hard cap 3.",
    )
    parser.add_argument(
        "--max-backoff-seconds",
        type=float,
        default=30.0,
        help="Maximum exponential backoff for 429/503; hard cap 60 seconds.",
    )
    parser.add_argument(
        "--allow-public-or-sanitized-content",
        action="store_true",
        help="Required acknowledgement that candidate/diff content will be sent to Google Gemini.",
    )
    args = parser.parse_args()

    if not args.allow_public_or_sanitized_content:
        parser.error("Pass --allow-public-or-sanitized-content only for public or approved sanitized samples.")
    input_path = args.input.expanduser().resolve()
    if not input_path.is_file():
        parser.error(f"Input file does not exist: {input_path}")
    if args.limit < 1:
        parser.error("--limit must be at least 1.")
    if not math.isfinite(args.request_delay_seconds) or not 0 <= args.request_delay_seconds <= 30:
        parser.error("--request-delay-seconds must be between 0 and 30.")
    if not 0 <= args.max_retries <= 3:
        parser.error("--max-retries must be between 0 and 3.")
    if not math.isfinite(args.max_backoff_seconds) or not 1 <= args.max_backoff_seconds <= 60:
        parser.error("--max-backoff-seconds must be between 1 and 60.")
    judge = GeminiJudgeClient.from_env()
    if judge is None:
        parser.error("Gemini Judge is not configured. Set GEMINI_API_KEY and PRGUARD_JUDGE_ENABLED=1 in the process environment or local .env.")

    rows = _load_rows(input_path)
    raw_test_path = args.raw_test.expanduser().resolve() if args.raw_test else None
    if raw_test_path is not None and not raw_test_path.is_file():
        parser.error(f"Raw test file does not exist: {raw_test_path}")
    raw_index = _raw_test_index(raw_test_path)
    selected = rows[: args.limit]
    cache = ConversationStore(ROOT / "outputs" / "evaluations" / "gemini_judge_cache.sqlite3")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output_rows: list[dict[str, Any]] = []
    counts = {
        "judged": 0,
        "skipped_missing_context": 0,
        "failed": 0,
        "cache_hits": 0,
        "network_attempts": 0,
        "retries": 0,
        "rate_limited_responses": 0,
    }
    latencies_ms: list[float] = []
    token_totals = {"prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    last_request_at: float | None = None

    for index, row in enumerate(selected):
        role_id = str(row.get("role_id", ""))
        candidate = _candidate_response(row)
        context, context_scope = _candidate_context(row)
        if not context and raw_index:
            context = _context_from_raw_test(row, raw_index)
            if context:
                context_scope = "reconstructed_public_crc_py_diff_hunk"
        if not role_id or not candidate or not context:
            counts["skipped_missing_context"] += 1
            output_rows.append({
                "case_id": row.get("case_id", row.get("pr_number", str(index))),
                "role_id": role_id,
                "status": "skipped_missing_context",
            })
            continue
        try:
            role = role_by_id(role_id)
        except KeyError:
            counts["skipped_missing_context"] += 1
            output_rows.append({"case_id": row.get("case_id", str(index)), "role_id": role_id, "status": "unknown_role"})
            continue

        validation = row.get("validation") or {}
        payload = {
            "role_id": role_id,
            "role_label": role.name,
            "role_scope": role.objective,
            "review_rules": list(role.review_rules),
            "issue": str(row.get("issue", ""))[:4000],
            "current_user_message": str(row.get("current_message", ""))[:1500],
            "diff": context[:9000],
            "draft_response": candidate[:2500],
            "deterministic_validation": validation,
            "deterministic_gate_passed": validation.get("status") in {"evidence_quote_match", "abstained"},
            "available_read_only_tools": [],
            "corrections_used": 0,
            "correction_limit": 5,
            "evaluation_context_scope": context_scope,
            "context_limitations": (
                "The archived record may contain a single hunk and omit the full PR, issue, repository state, and CI context."
            ),
        }
        fingerprint = _fingerprint(
            payload,
            model=judge.model,
            prompt_version=JUDGE_PROMPT_VERSION,
        )
        cached_before_request = cache.get_judge_cache(fingerprint) is not None
        try:
            if cached_before_request:
                # Cache reuse never incurs pacing delay or an API attempt.
                result = judge.evaluate(payload, cache_store=cache)
            else:
                result = None
                for attempt in range(args.max_retries + 1):
                    wait_seconds = _wait_for_request_slot(args.request_delay_seconds, last_request_at)
                    if wait_seconds:
                        time.sleep(wait_seconds)
                    last_request_at = time.monotonic()
                    counts["network_attempts"] += 1
                    try:
                        result = judge.evaluate(payload, cache_store=cache)
                        break
                    except JudgeUnavailableError as exc:
                        status = _retryable_status(exc)
                        if status is None:
                            raise
                        counts["rate_limited_responses"] += 1
                        if attempt >= args.max_retries:
                            raise
                        counts["retries"] += 1
                        backoff_seconds = min(
                            args.max_backoff_seconds,
                            max(1.0, args.request_delay_seconds) * (2 ** attempt),
                        )
                        time.sleep(backoff_seconds)
                if result is None:
                    raise JudgeUnavailableError("Judge request ended without a result.")
            counts["judged"] += 1
            counts["cache_hits"] += int(bool(result.get("cache_hit")))
            output_rows.append({
                "case_id": row.get("case_id", row.get("pr_number", str(index))),
                "repo": row.get("repo", ""),
                "pr_number": row.get("pr_number", ""),
                "role_id": role_id,
                "status": "judged",
                "evaluation_type": "candidate_quality_shadow_not_reference_coverage",
                "judge": result,
                "semantic_accuracy_claimed": False,
                "reference_comment_sent_to_judge": False,
            })
            if not result.get("cache_hit"):
                latency = result.get("latency_ms")
                if isinstance(latency, (int, float)):
                    latencies_ms.append(float(latency))
                usage = result.get("usage") or {}
                for name in token_totals:
                    value = usage.get(name, 0)
                    if isinstance(value, (int, float)):
                        token_totals[name] += int(value)
        except JudgeUnavailableError as exc:
            counts["failed"] += 1
            output_rows.append({
                "case_id": row.get("case_id", row.get("pr_number", str(index))),
                "role_id": role_id,
                "status": "judge_error",
                "error": str(exc),
            })

    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output_rows),
        encoding="utf-8",
    )
    ordered_latencies = sorted(latencies_ms)
    metrics = {
        "evaluation_type": "candidate_quality_shadow_not_reference_coverage",
        "reference_comment_sent_to_judge": False,
        "candidate_generation_repeated": False,
        "real_api_calls": counts["judged"] - counts["cache_hits"],
        "cache_hits": counts["cache_hits"],
        "mean_latency_ms_uncached": round(sum(ordered_latencies) / len(ordered_latencies), 1) if ordered_latencies else None,
        "p95_latency_ms_uncached": ordered_latencies[min(len(ordered_latencies) - 1, max(0, math.ceil(len(ordered_latencies) * 0.95) - 1))] if ordered_latencies else None,
        "token_totals_uncached": token_totals,
        "semantic_accuracy_claimed": False,
        "metric_note": "This script judges candidate quality only. Use evaluate_reference_coverage_with_gemini.py for post-hoc reviewer-comment coverage; neither output is a verified defect ground truth.",
    }
    request_policy = {
        "minimum_uncached_request_interval_seconds": args.request_delay_seconds,
        "max_retries_for_429_503": args.max_retries,
        "max_backoff_seconds": args.max_backoff_seconds,
        "cache_hits_sleep": False,
    }
    print(json.dumps({"counts": counts, "metrics": metrics, "request_policy": request_policy, "output": str(args.output)}, ensure_ascii=False, indent=2))
    return 0 if counts["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
