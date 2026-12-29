from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import threading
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

from prguard.agent_graph import ReviewAgentGraph, create_sqlite_checkpointer  # noqa: E402
from prguard.conversation_store import ConversationStore  # noqa: E402
from prguard.data import PROCESSED_DIR, read_jsonl  # noqa: E402
from prguard.llm_judge import GeminiJudgeClient, JudgeUnavailableError  # noqa: E402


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


def _raw_test_index(path: Path) -> dict[tuple[str, str, str, str], list[str]]:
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
    snippets = []
    for finding in validation.get("findings", []) or []:
        evidence = finding.get("evidence") if isinstance(finding, dict) else None
        if isinstance(evidence, dict) and evidence.get("snippet"):
            snippets.append(str(evidence["snippet"]))
    gold = row.get("gold_evidence_line") or {}
    line = row.get("weak_line_number", row.get("line_number", gold.get("line_number", "")))
    key = (
        str(row.get("repo", "")).casefold(),
        str(row.get("pr_number", "")),
        str(row.get("file_path", "")),
        str(line),
    )
    candidates = index.get(key, [])
    for snippet in snippets:
        matched = [candidate for candidate in candidates if snippet in candidate]
        if matched:
            return matched[0]
    return candidates[0] if candidates else ""


def _available_diff(row: dict[str, Any], raw_index: dict[tuple[str, str, str, str], list[str]]) -> str:
    return str(
        row.get("submitted_diff")
        or row.get("diff")
        or row.get("held_out_diff_prompt")
        or _restore_diff(row, raw_index)
    )


def _record_key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(row.get("role_id", "")),
        str(row.get("repo", "")).casefold(),
        str(row.get("pr_number", "")),
        str(row.get("file_path", "")),
    )


def _legacy_roles(row: dict[str, Any], role_id: str) -> list[str]:
    return [role_id] if str(row.get("route", "")) == "legacy_by_role" else []


def _summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "cases": len(records),
        "quality_status": dict(Counter(record.get("quality_status", "unknown") for record in records)),
        "validation_status": dict(Counter((record.get("validation") or {}).get("status", "unknown") for record in records)),
        "cases_with_revisions": sum(int(record.get("correction_count", 0) or 0) > 0 for record in records),
        "total_revision_generation_calls": sum(int(record.get("revision_generation_calls", 0) or 0) for record in records),
        "judge_decisions": dict(Counter(
            item.get("decision", "unknown")
            for record in records
            for item in (record.get("quality_trace") or [])
        )),
        "judge_errors": dict(Counter(
            str((record.get("judge_result") or {}).get("error", ""))
            for record in records
            if (record.get("judge_result") or {}).get("status") == "unavailable"
        )),
        "candidate_generation_repeated_for_initial_draft": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Replay saved PRGuard candidates through the current LangGraph/Gemini ReAct loop. "
            "The initial candidate is reused; Qwen runs only if a correction is needed."
        )
    )
    parser.add_argument("--input", required=True, type=Path, help="Saved prediction JSON with model_response and validation.")
    parser.add_argument("--raw-test", required=True, type=Path, help="Public CRC-PY test JSON used to restore saved diff hunks.")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "evaluations" / "react_candidate_replay.json")
    parser.add_argument("--limit", type=int, default=50, help="Maximum saved candidates to replay.")
    parser.add_argument("--dry-run", action="store_true", help="Check candidate/diff completeness without loading model or key.")
    parser.add_argument(
        "--allow-public-or-sanitized-content",
        action="store_true",
        help="Acknowledge that public/sanitized diff and candidate text will be sent to Google Gemini.",
    )
    parser.add_argument("--judge-min-interval-seconds", type=float, default=6.0)
    parser.add_argument("--judge-max-retries", type=int, default=1)
    parser.add_argument("--judge-retry-base-seconds", type=float, default=30.0)
    parser.add_argument("--max-new-tokens", type=int, default=180)
    args = parser.parse_args()

    if args.limit < 1:
        parser.error("--limit must be at least 1.")
    if args.judge_min_interval_seconds < 0:
        parser.error("--judge-min-interval-seconds cannot be negative.")
    if not 0 <= args.judge_max_retries <= 3:
        parser.error("--judge-max-retries must be between 0 and 3.")
    input_path = args.input.expanduser().resolve()
    raw_path = args.raw_test.expanduser().resolve()
    if not input_path.is_file():
        parser.error(f"Input prediction file does not exist: {input_path}")
    if not raw_path.is_file():
        parser.error(f"CRC-PY raw test JSON does not exist: {raw_path}")
    output_path = args.output.expanduser().resolve()
    if output_path.exists() and not args.dry_run:
        parser.error(f"Output already exists; choose a new output path: {output_path}")

    rows = _load_rows(input_path)[: args.limit]
    raw_index = _raw_test_index(raw_path)
    eligible = []
    missing = Counter()
    for row in rows:
        response = str(row.get("model_response") or row.get("response") or "").strip()
        validation = row.get("validation") or {}
        diff = _available_diff(row, raw_index)
        reference = str(row.get("human_reference_comment") or row.get("reference_comment") or "").strip()
        if not response:
            missing["candidate"] += 1
        if not diff:
            missing["diff"] += 1
        if not reference:
            missing["reference_comment"] += 1
        if response and diff and reference and row.get("role_id"):
            eligible.append((row, response, validation, diff, reference))

    preview = {
        "input_cases": len(rows),
        "eligible_saved_candidates": len(eligible),
        "missing": dict(missing),
        "initial_candidates_to_reuse": len(eligible),
        "judge_requests_upper_bound": len(eligible) * (int(os.getenv("PRGUARD_MAX_ROLE_CORRECTIONS", "5")) + 1),
        "candidate_generation_repeated_for_initial_draft": False,
        "reference_comment_sent_to_runtime_graph": False,
        "reviewer_note": "Reference comments are retained only in the final output for post-hoc coverage evaluation; they are excluded from graph inputs.",
    }
    if args.dry_run:
        print(json.dumps(preview, ensure_ascii=False, indent=2))
        return 0
    if not args.allow_public_or_sanitized_content:
        parser.error("Pass --allow-public-or-sanitized-content only for public or approved sanitized samples.")

    # The local .env is loaded above; these process-level settings pace this batch
    # without modifying the user's secret file or changing interactive defaults.
    os.environ["PRGUARD_JUDGE_MIN_INTERVAL_SECONDS"] = str(args.judge_min_interval_seconds)
    os.environ["PRGUARD_JUDGE_MAX_RETRIES"] = str(args.judge_max_retries)
    os.environ["PRGUARD_JUDGE_RETRY_BASE_SECONDS"] = str(args.judge_retry_base_seconds)
    judge = GeminiJudgeClient.from_env()
    if judge is None:
        parser.error("Gemini Judge is not configured. Set a rotated GEMINI_API_KEY in the ignored local .env.")

    import torch
    from prguard.local_model import generate_review, load_local_model

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing to run saved-candidate ReAct revisions on CPU.")
    retrieval_rows = read_jsonl(PROCESSED_DIR / "train.jsonl", limit=2500)
    if not retrieval_rows:
        raise FileNotFoundError("The runtime training-comment corpus is missing; prepare public CRC-PY train.jsonl first.")
    legacy_role_ids = sorted({role_id for row, *_ in eligible if (role_id := str(row.get("role_id", ""))) and role_id == "test_reviewer"})
    base_model = ROOT / "models" / "base" / "Qwen3-1.7B"
    selected_adapter = ROOT / "outputs" / "adapters" / "by-role-selected"
    legacy_adapter = ROOT / "outputs" / "adapters" / "by-role"
    for role_id in sorted({str(row.get("role_id", "")) for row, *_ in eligible}):
        adapter_root = legacy_adapter if role_id in legacy_role_ids else selected_adapter
        if not (adapter_root / role_id / "adapter_config.json").is_file():
            raise FileNotFoundError(f"Missing adapter configuration for {role_id}.")

    print("Loading local Qwen only for Judge-requested revisions…", flush=True)
    tokenizer, model = load_local_model(
        str(base_model),
        str(selected_adapter),
        legacy_adapter_root=str(legacy_adapter),
        legacy_role_ids=legacy_role_ids,
    )
    generation_counts: Counter[str] = Counter()

    def generate(**kwargs: Any) -> str:
        generation_counts["qwen_revision_calls"] += 1
        return generate_review(
            tokenizer,
            model,
            system_prompt=kwargs["system_prompt"],
            user_prompt=kwargs["user_prompt"],
            adapter_name=kwargs.get("adapter_name"),
            max_new_tokens=args.max_new_tokens,
            deterministic=True,
        )

    records: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="prguard-saved-react-replay-") as temporary:
        store = ConversationStore(Path(temporary) / "conversations.sqlite3")
        checkpointer, connection = create_sqlite_checkpointer(Path(temporary) / "checkpoints.sqlite3")
        agent = ReviewAgentGraph(
            generate=generate,
            training_examples=retrieval_rows,
            conversation_store=store,
            checkpointer=checkpointer,
            judge_client=judge,
            execution_lock=threading.RLock(),
        )
        try:
            for index, (source, original_response, original_validation, diff, reference) in enumerate(eligible, 1):
                role_id = str(source["role_id"])
                repo = str(source.get("repo", ""))
                file_path = str(source.get("file_path", ""))
                issue = str(source.get("issue") or f"Repository: {repo}\nFile: {file_path}")
                initial_result = {
                    "role_id": role_id,
                    "response": original_response,
                    "validation": original_validation,
                    "tool_trace": list(source.get("tool_trace") or []),
                    "source_candidate_reused": True,
                }
                initial_generation_count = generation_counts["qwen_revision_calls"]
                try:
                    state = agent.invoke({
                        "conversation_id": f"saved-react-replay-{index:03d}",
                        "mcp_enabled": False,
                        "issue": issue,
                        "diff": diff,
                        "current_message": str(source.get("current_message") or "Review this change for a concrete, evidence-supported issue. If none is established, abstain."),
                        "conversation_history": [],
                        "selected_role_ids": [role_id],
                        "evidence_aware": True,
                        "legacy_role_ids": legacy_role_ids,
                        "tone_mode": str(source.get("tone_mode") or "中性专业"),
                        "repo_root": "",
                        "reflexion_enabled": False,
                        "initial_candidate_role_id": role_id,
                        "initial_candidate_result": initial_result,
                    })
                    results = state.get("results") or []
                    if not results:
                        raise RuntimeError("Graph returned no role result.")
                    result = results[0]
                    record = {
                        "case_id": source.get("case_id", str(index)),
                        "role_id": role_id,
                        "repo": repo,
                        "pr_number": str(source.get("pr_number", "")),
                        "file_path": file_path,
                        "route": source.get("route", ""),
                        "human_reference_comment": reference,
                        "weak_line_number": source.get("weak_line_number", source.get("line_number")),
                        "gold_evidence_line": source.get("gold_evidence_line"),
                        "submitted_diff": diff,
                        "initial_model_response": original_response,
                        "initial_validation": original_validation,
                        "model_response": result.get("response", ""),
                        "validation": result.get("validation", {}),
                        "quality_status": result.get("quality_status", ""),
                        "correction_count": result.get("correction_count", 0),
                        "quality_trace": result.get("quality_trace", []),
                        "revision_history": result.get("revision_history", []),
                        "judge_result": result.get("judge_result", {}),
                        "agent_trace": state.get("agent_trace", []),
                        "tool_trace": result.get("tool_trace", []),
                        "revision_generation_calls": generation_counts["qwen_revision_calls"] - initial_generation_count,
                        "initial_candidate_reused": True,
                        "reference_sent_to_runtime_graph": False,
                        "run_error": "",
                    }
                except Exception as exc:
                    record = {
                        "case_id": source.get("case_id", str(index)),
                        "role_id": role_id,
                        "repo": repo,
                        "pr_number": str(source.get("pr_number", "")),
                        "file_path": file_path,
                        "human_reference_comment": reference,
                        "submitted_diff": diff,
                        "initial_model_response": original_response,
                        "initial_validation": original_validation,
                        "model_response": "",
                        "validation": {"status": "run_error", "error": f"{type(exc).__name__}: {exc}"[:400]},
                        "quality_status": "run_error",
                        "correction_count": 0,
                        "quality_trace": [],
                        "revision_history": [],
                        "judge_result": {},
                        "revision_generation_calls": generation_counts["qwen_revision_calls"] - initial_generation_count,
                        "initial_candidate_reused": True,
                        "reference_sent_to_runtime_graph": False,
                        "run_error": f"{type(exc).__name__}: {exc}"[:400],
                    }
                records.append(record)
                print(
                    f"Replayed {index}/{len(eligible)}: {role_id} {repo}#{source.get('pr_number', '')} "
                    f"({record.get('quality_status', 'unknown')}, qwen_revisions={record.get('revision_generation_calls', 0)})",
                    flush=True,
                )
        finally:
            connection.close()

    report = {
        "benchmark": "PRGuard saved-candidate ReAct replay",
        "candidate_generation_repeated_for_initial_draft": False,
        "reference_sent_to_runtime_graph": False,
        "judge_provider": "Google Gemini API",
        "judge_model": judge.model,
        "privacy_scope": "Public/sanitized saved CRC-PY candidate and reconstructed diff; no private repository snapshot.",
        "input_summary": preview,
        "qwen_revision_calls": generation_counts["qwen_revision_calls"],
        "semantic_accuracy_claimed": False,
        "predictions": records,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    status_counts = dict(Counter(record.get("quality_status", "unknown") for record in records))
    print(json.dumps({
        "cases": len(records),
        "quality_status": status_counts,
        "qwen_revision_calls": generation_counts["qwen_revision_calls"],
        "candidate_generation_repeated_for_initial_draft": False,
        "output": str(output_path),
    }, ensure_ascii=False, indent=2))
    return 1 if any(record.get("run_error") for record in records) else 0


if __name__ == "__main__":
    raise SystemExit(main())
