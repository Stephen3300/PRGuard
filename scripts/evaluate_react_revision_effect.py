from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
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


LABEL_SCORE = {"none": 0.0, "partial": 0.5, "full": 1.0}
VALID_LABELS = {*LABEL_SCORE, "not_assessable"}


def _load_rows(path: Path) -> list[dict[str, Any]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(value, list):
        rows = value
    elif isinstance(value, dict):
        rows = value.get("predictions", value.get("samples", value.get("rows", [])))
    else:
        rows = []
    if not isinstance(rows, list):
        raise ValueError("Input must be a list or contain predictions/samples/rows.")
    return [row for row in rows if isinstance(row, dict)]


def _candidate_comment(response: str, validation: dict[str, Any]) -> str:
    findings = validation.get("findings") or []
    if findings:
        comments = [
            str(item.get("review_comment") or item.get("finding") or "").strip()
            for item in findings
            if isinstance(item, dict)
        ]
        text = "\n\n".join(value for value in comments if value)
        if text:
            return text[:3000]
    raw = str(response or "").strip()
    if not raw:
        return ""
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return raw[:3000]
    if not isinstance(parsed, dict):
        return raw[:3000]
    if parsed.get("review_comment"):
        return str(parsed["review_comment"]).strip()[:3000]
    if parsed.get("abstain_reason"):
        return str(parsed["abstain_reason"]).strip()[:1000]
    parsed_findings = parsed.get("findings") or []
    return "\n\n".join(
        str(item.get("review_comment") or item.get("finding") or "").strip()
        for item in parsed_findings
        if isinstance(item, dict)
    )[:3000]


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


def _restore_diff(row: dict[str, Any], index: dict[tuple[str, str, str, str], list[str]]) -> str:
    validation = row.get("validation") or {}
    evidence_snippets = []
    for finding in validation.get("findings", []) or []:
        evidence = finding.get("evidence") if isinstance(finding, dict) else None
        if isinstance(evidence, dict) and evidence.get("snippet"):
            evidence_snippets.append(str(evidence["snippet"]))
    for item in row.get("revision_history", []) or []:
        for finding in (item.get("validation") or {}).get("findings", []) or []:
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


def _candidate_pair(row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    history = sorted(
        [item for item in (row.get("revision_history") or []) if isinstance(item, dict)],
        key=lambda item: int(item.get("attempt", 0)),
    )
    if history:
        first = history[0]
        initial_response = str(first.get("response", ""))
        initial_validation = dict(first.get("validation") or {})
        initial_attempt = int(first.get("attempt", 0)) + 1
    else:
        initial_response = str(row.get("model_response") or row.get("response") or "")
        initial_validation = dict(row.get("validation") or {})
        initial_attempt = 1
    final_response = str(row.get("model_response") or row.get("response") or "")
    final_validation = dict(row.get("validation") or {})
    final_attempt = initial_attempt + int(row.get("correction_count", 0) or 0)
    return (
        {
            "stage": "initial",
            "response": initial_response,
            "validation": initial_validation,
            "attempt": initial_attempt,
        },
        {
            "stage": "final",
            "response": final_response,
            "validation": final_validation,
            "attempt": final_attempt,
        },
    )


def _aggregate(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    transitions: Counter[str] = Counter()
    deltas: list[float] = []
    initial_covered: list[float] = []
    final_covered: list[float] = []
    paired_assessable = 0
    corrections = []
    for pair in pairs:
        initial = pair.get("initial", {})
        final = pair.get("final", {})
        ilabel = initial.get("label")
        flabel = final.get("label")
        if ilabel in VALID_LABELS and flabel in VALID_LABELS:
            transitions[f"{ilabel}_to_{flabel}"] += 1
        if ilabel in LABEL_SCORE and flabel in LABEL_SCORE:
            paired_assessable += 1
            initial_score = LABEL_SCORE[ilabel]
            final_score = LABEL_SCORE[flabel]
            deltas.append(final_score - initial_score)
            initial_covered.append(1.0 if ilabel in {"full", "partial"} else 0.0)
            final_covered.append(1.0 if flabel in {"full", "partial"} else 0.0)
        corrections.append(int(pair.get("correction_count", 0) or 0))
    return {
        "paired_cases": len(pairs),
        "paired_assessable_cases": paired_assessable,
        "initial_full_or_partial_rate": round(sum(initial_covered) / len(initial_covered), 4) if initial_covered else None,
        "final_full_or_partial_rate": round(sum(final_covered) / len(final_covered), 4) if final_covered else None,
        "paired_mean_ordinal_coverage_delta": round(sum(deltas) / len(deltas), 4) if deltas else None,
        "label_transitions": dict(sorted(transitions.items())),
        "mean_corrections_per_case": round(sum(corrections) / len(corrections), 3) if corrections else None,
        "cases_with_revision": sum(value > 0 for value in corrections),
        "interpretation": (
            "Paired Gemini post-hoc reviewer-comment coverage proxy for initial versus final saved candidates; "
            "not semantic accuracy or ground truth."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate initial and final saved ReAct candidates on the same PR cases. "
            "This reuses candidates and never regenerates Qwen responses."
        )
    )
    parser.add_argument("--input", required=True, type=Path, help="Saved ReAct predictions JSON with revision_history.")
    parser.add_argument("--raw-test", type=Path, help="Optional CRC-PY raw test JSON to restore diff hunks.")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "evaluations" / "gemini_react_revision_effect.json")
    parser.add_argument("--limit", type=int, default=50, help="Maximum PR cases, up to two Judge requests per case.")
    parser.add_argument("--dry-run", action="store_true", help="Check paired-record completeness without a key or API call.")
    parser.add_argument(
        "--allow-public-or-sanitized-content",
        action="store_true",
        help="Acknowledge that the public/sanitized diff, candidates, and reviewer comments will be sent to Google.",
    )
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be at least 1.")
    input_path = args.input.expanduser().resolve()
    if not input_path.is_file():
        parser.error(f"Input file does not exist: {input_path}")
    rows = _load_rows(input_path)[: args.limit]
    raw_path = args.raw_test.expanduser().resolve() if args.raw_test else None
    if raw_path is not None and not raw_path.is_file():
        parser.error(f"Raw test file does not exist: {raw_path}")
    raw_index = _raw_test_index(raw_path)
    eligible = []
    missing_reference = missing_candidate = missing_diff = missing_react_trace = 0
    for index, row in enumerate(rows, 1):
        reference = str(row.get("human_reference_comment") or row.get("reference_comment") or "").strip()
        initial, final = _candidate_pair(row)
        initial_comment = _candidate_comment(initial["response"], initial["validation"])
        final_comment = _candidate_comment(final["response"], final["validation"])
        diff = str(row.get("submitted_diff") or row.get("diff") or row.get("held_out_diff_prompt") or "")
        if not diff and raw_index:
            diff = _restore_diff(row, raw_index)
        if not reference:
            missing_reference += 1
        if not initial_comment or not final_comment:
            missing_candidate += 1
        if not diff:
            missing_diff += 1
        quality_trace = row.get("quality_trace") or []
        has_live_judge_trace = any(
            isinstance(item, dict) and item.get("judge_model")
            for item in quality_trace
        )
        if not has_live_judge_trace:
            missing_react_trace += 1
        if reference and initial_comment and final_comment and diff and has_live_judge_trace:
            eligible.append((index, row, reference, diff, initial, final))

    dry_summary = {
        "input_cases": len(rows),
        "eligible_paired_cases": len(eligible),
        "initial_and_final_candidates_present": len(rows) - missing_candidate,
        "cases_with_revision_history": sum(bool(row.get("revision_history")) for row in rows),
        "cases_with_nonzero_corrections": sum(int(row.get("correction_count", 0) or 0) > 0 for row in rows),
        "cases_missing_live_gemini_judge_trace": missing_react_trace,
        "missing_reference_comment_cases": missing_reference,
        "cases_missing_one_or_more_candidates": missing_candidate,
        "cases_missing_diff": missing_diff,
        "judge_requests_if_run": len(eligible) * 2,
        "candidate_generation_repeated": False,
    }
    if args.dry_run:
        print(json.dumps(dry_summary, ensure_ascii=False, indent=2))
        return 0
    if not args.allow_public_or_sanitized_content:
        parser.error("Pass --allow-public-or-sanitized-content only for public or approved sanitized samples.")
    judge = GeminiJudgeClient.from_env()
    if judge is None:
        parser.error("Gemini Judge is not configured. Set a rotated GEMINI_API_KEY and PRGUARD_JUDGE_ENABLED=1 in local .env.")

    cache = ConversationStore(ROOT / "outputs" / "evaluations" / "gemini_judge_cache.sqlite3")
    pair_records = []
    errors = 0
    for number, (source_index, row, reference, diff, initial, final) in enumerate(eligible, 1):
        record: dict[str, Any] = {
            "case_id": row.get("case_id", row.get("pr_number", str(source_index))),
            "repo": row.get("repo", ""),
            "pr_number": row.get("pr_number", ""),
            "role_id": row.get("role_id", "unknown"),
            "correction_count": int(row.get("correction_count", 0) or 0),
            "initial": {},
            "final": {},
        }
        for candidate in (initial, final):
            validation = candidate["validation"]
            comment = _candidate_comment(candidate["response"], validation)
            abstained = validation.get("status") == "abstained" or not comment
            payload = {
                "role_id": record["role_id"],
                "issue": str(row.get("issue") or "")[:2000],
                "diff": diff[:9000],
                "candidate_comment": comment[:3000],
                "candidate_abstained": abstained,
                "candidate_evidence_gate_status": str(validation.get("status") or "missing"),
                "reference_comment": reference[:3000],
                "evaluation_only_warning": "Post-generation evaluation only; reference comment was not supplied to the generator.",
            }
            stage_record = {
                "attempt": candidate["attempt"],
                "evidence_gate_status": payload["candidate_evidence_gate_status"],
                "candidate_abstained": abstained,
            }
            try:
                result = judge.evaluate_reference_coverage(payload, cache_store=cache)
                stage_record.update({
                    **result["decision"],
                    "cache_hit": result.get("cache_hit", False),
                    "latency_ms": result.get("latency_ms"),
                    "usage": result.get("usage", {}),
                    "judge_model": result.get("model"),
                })
            except JudgeUnavailableError as exc:
                errors += 1
                stage_record.update({"label": "judge_error", "error": str(exc)})
            record[candidate["stage"]] = stage_record
        pair_records.append(record)
        print(f"Judged paired case {number}/{len(eligible)}: {record['role_id']} {record.get('repo', '')}#{record.get('pr_number', '')}", flush=True)

    report = {
        "benchmark": "Paired initial-versus-final ReAct reference-comment coverage",
        "provider": "Google Gemini API",
        "model": judge.model,
        "candidate_generation_repeated": False,
        "reference_sent_to_generator": False,
        "semantic_accuracy_claimed": False,
        "input_summary": dry_summary,
        "summary": _aggregate(pair_records),
        "judge_error_count": errors,
        "pairs": pair_records,
    }
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"summary": report["summary"], "judge_error_count": errors, "output": str(output)}, ensure_ascii=False, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
