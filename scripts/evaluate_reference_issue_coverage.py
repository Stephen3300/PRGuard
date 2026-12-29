from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import threading
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from prepare_evidence_sft import make_evidence_example  # noqa: E402
from prguard.agent_graph import ReviewAgentGraph, create_sqlite_checkpointer  # noqa: E402
from prguard.conversation_store import ConversationStore  # noqa: E402
from prguard.data import load_examples, read_jsonl  # noqa: E402
from prguard.diff_evidence import EvidenceLine, parse_unified_diff  # noqa: E402
from prguard.guardrails import validate_role_comment_evidence  # noqa: E402
from prguard.roles import ROLES  # noqa: E402


ROLE_IDS = tuple(role.role_id for role in ROLES)
LEGACY_ROLE_IDS = ("test_reviewer",)


def _first_existing(project_path: Path, archived_path: Path) -> Path:
    """Use the portable project asset path, or the local process-material copy."""
    return project_path if project_path.exists() else archived_path


def _repo_pr(source: dict[str, Any]) -> tuple[str, str]:
    return (
        str(source.get("repo", "")).casefold(),
        str(source.get("pr_number", "")),
    )


def _line_matches_gold(line: EvidenceLine | None, gold: dict[str, Any] | None) -> bool:
    if line is None or gold is None:
        return False
    return (
        (not line.file_path or line.file_path == gold.get("file_path"))
        and line.line_number == gold.get("line_number")
        and line.side == gold.get("side")
        and line.text == gold.get("text")
    )


def _predicted_line_from_validation(
    validation: dict[str, Any], diff: str, default_file_path: str
) -> EvidenceLine | None:
    findings = validation.get("findings", [])
    for finding in findings:
        evidence = finding.get("evidence")
        if isinstance(evidence, dict):
            return EvidenceLine(
                evidence_id=str(finding.get("evidence_id", evidence.get("evidence_id", ""))),
                file_path=str(evidence.get("file_path", default_file_path)),
                line_number=evidence.get("line_number"),
                side=str(evidence.get("side", "")),
                text=str(evidence.get("snippet", evidence.get("evidence", ""))),
            )
        if isinstance(evidence, str) and evidence.strip():
            quote_lines = [line.strip() for line in evidence.splitlines() if line.strip()]
            for changed_line in parse_unified_diff(diff, default_file_path=default_file_path):
                if any(
                    quote in changed_line.text or changed_line.text.strip() in quote
                    for quote in quote_lines
                ):
                    return changed_line
    return None


def _load_training_keys(path: Path) -> set[tuple[str, str]]:
    rows = read_jsonl(path)
    keys = {
        _repo_pr(row.get("source", {}))
        for row in rows
        if isinstance(row.get("source"), dict)
    }
    return keys


def _select_fresh_cases(
    *,
    external_test: Path,
    prior_report: Path,
    evidence_train: Path,
    retrieval_train: list[dict[str, Any]],
    samples_per_role: int,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, int]]:
    raw_rows = json.loads(external_test.read_text(encoding="utf-8"))
    previous = json.loads(prior_report.read_text(encoding="utf-8"))
    previous_keys = {
        (str(row.get("repo", "")).casefold(), str(row.get("pr_number", "")))
        for row in previous.get("predictions", [])
    }
    training_keys = _load_training_keys(evidence_train)
    training_keys.update(
        _repo_pr(row.get("source", {}))
        for row in retrieval_train
        if isinstance(row.get("source"), dict)
    )

    by_role: dict[str, dict[tuple[str, str], dict[str, Any]]] = {
        role_id: {} for role_id in ROLE_IDS
    }
    filtered = {
        "raw_records": len(raw_rows),
        "excluded_previous_test_records": 0,
        "excluded_training_overlap_records": 0,
        "excluded_unmappable_records": 0,
    }
    for raw in raw_rows:
        example = make_evidence_example(raw)
        if example is None:
            filtered["excluded_unmappable_records"] += 1
            continue
        source = example["source"]
        key = _repo_pr(source)
        if key in previous_keys:
            filtered["excluded_previous_test_records"] += 1
            continue
        if key in training_keys:
            filtered["excluded_training_overlap_records"] += 1
            continue
        role_id = str(example["role_id"])
        if role_id not in by_role:
            continue
        example["raw_code"] = str(raw.get("code") or "")
        # This dataset provides one reviewed file diff, not the full PR or issue body.
        by_role[role_id].setdefault(key, example)

    for role_id in by_role:
        by_role[role_id] = dict(sorted(
            by_role[role_id].items(),
            key=lambda item: hashlib.sha256(
                f"{item[0][0]}:{item[0][1]}:{role_id}".encode("utf-8")
            ).hexdigest(),
        ))

    selected: dict[str, list[dict[str, Any]]] = {role_id: [] for role_id in ROLE_IDS}
    used_keys: set[tuple[str, str]] = set(previous_keys)
    positions = {role_id: 0 for role_id in ROLE_IDS}
    candidates = {
        role_id: list(rows.values()) for role_id, rows in by_role.items()
    }
    while any(len(selected[role_id]) < samples_per_role for role_id in ROLE_IDS):
        progressed = False
        for role_id in ROLE_IDS:
            if len(selected[role_id]) >= samples_per_role:
                continue
            while positions[role_id] < len(candidates[role_id]):
                row = candidates[role_id][positions[role_id]]
                positions[role_id] += 1
                key = _repo_pr(row["source"])
                if key in used_keys:
                    continue
                used_keys.add(key)
                selected[role_id].append(row)
                progressed = True
                break
        if not progressed and any(
            len(selected[role_id]) < samples_per_role for role_id in ROLE_IDS
        ):
            counts = {role_id: len(rows) for role_id, rows in by_role.items()}
            raise RuntimeError(
                f"Not enough fresh, evidence-mappable repo/PR samples per role: {counts}"
            )

    all_keys = {
        _repo_pr(row["source"])
        for role_rows in selected.values()
        for row in role_rows
    }
    if len(all_keys) != samples_per_role * len(ROLE_IDS):
        raise RuntimeError("Fresh sample contains duplicate repo/PR keys across roles.")
    if all_keys & previous_keys:
        raise RuntimeError("Fresh sample overlaps the previous paired evaluation.")
    if all_keys & training_keys:
        raise RuntimeError("Fresh sample overlaps one of the training corpora.")
    return selected, filtered


def _make_run_list(selected: dict[str, list[dict[str, Any]]]) -> list[tuple[str, dict[str, Any]]]:
    return [
        (role_id, row)
        for role_id in ROLE_IDS
        for row in selected[role_id]
    ]


def _prediction_key(role_id: str, repo: str, pr_number: str, file_path: str) -> tuple[str, str, str, str]:
    return (role_id, repo.casefold(), str(pr_number), file_path)


def _resumable_prediction(row: dict[str, Any]) -> bool:
    validation = row.get("validation") or {}
    quality_status = str(row.get("quality_status", ""))
    return bool(
        str(row.get("model_response", "")).strip()
        and validation.get("status") != "run_error"
        and quality_status
        and quality_status != "judge_unavailable"
        and row.get("quality_trace") is not None
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run PRGuard's current mixed Adapter route on fresh CRC-PY test PRs. "
            "Judge coverage of the original reviewer comment, not semantic correctness."
        )
    )
    parser.add_argument(
        "--external-test",
        type=Path,
        default=_first_existing(
            ROOT / "data" / "raw" / "crc-py-dataset" / "data" / "test" / "test.json",
            ROOT.parent / "PRGuard_过程材料" / "local_runtime" / "data" / "raw" / "crc-py-dataset" / "data" / "test" / "test.json",
        ),
    )
    parser.add_argument(
        "--prior-report",
        type=Path,
        default=_first_existing(
            ROOT / "outputs" / "evaluations" / "selected_vs_legacy_external_test.json",
            ROOT.parent / "PRGuard_过程材料" / "local_runtime" / "outputs" / "evaluations" / "selected_vs_legacy_external_test.json",
        ),
    )
    parser.add_argument(
        "--evidence-train",
        type=Path,
        default=_first_existing(
            ROOT / "data" / "processed" / "evidence_selected" / "train.jsonl",
            ROOT.parent / "PRGuard_过程材料" / "local_runtime" / "data" / "processed" / "evidence_selected" / "train.jsonl",
        ),
    )
    parser.add_argument(
        "--retrieval-train",
        type=Path,
        default=ROOT / "data" / "processed" / "train.jsonl",
    )
    parser.add_argument("--base-model", type=Path, default=ROOT / "models" / "base" / "Qwen3-1.7B")
    parser.add_argument("--selected-adapter-root", type=Path, default=ROOT / "outputs" / "adapters" / "by-role-selected")
    parser.add_argument("--legacy-adapter-root", type=Path, default=ROOT / "outputs" / "adapters" / "by-role")
    parser.add_argument("--samples-per-role", type=int, default=10)
    parser.add_argument("--max-new-tokens", type=int, default=180)
    parser.add_argument(
        "--resume-from",
        type=Path,
        help="Optional prior run JSON; reuse successful same-case ReAct outputs and rerun only failed/missing cases.",
    )
    parser.add_argument(
        "--judge-min-interval-seconds",
        type=float,
        default=6.0,
        help="Minimum spacing between uncached Gemini calls during this batch run.",
    )
    parser.add_argument("--judge-max-retries", type=int, default=1, help="Bounded 429/503 retries per Judge call.")
    parser.add_argument("--judge-retry-base-seconds", type=float, default=30.0)
    parser.add_argument("--dry-run", action="store_true", help="Validate fresh sampling and overlap without loading the model.")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "evaluations" / "reference_issue_coverage_current_route.json",
    )
    args = parser.parse_args()

    if args.judge_min_interval_seconds < 0:
        parser.error("--judge-min-interval-seconds cannot be negative.")
    if not 0 <= args.judge_max_retries <= 3:
        parser.error("--judge-max-retries must be between 0 and 3.")
    if args.judge_retry_base_seconds < 1:
        parser.error("--judge-retry-base-seconds must be at least 1.")
    os.environ["PRGUARD_JUDGE_MIN_INTERVAL_SECONDS"] = str(args.judge_min_interval_seconds)
    os.environ["PRGUARD_JUDGE_MAX_RETRIES"] = str(args.judge_max_retries)
    os.environ["PRGUARD_JUDGE_RETRY_BASE_SECONDS"] = str(args.judge_retry_base_seconds)

    for path in (args.external_test, args.prior_report, args.evidence_train, args.retrieval_train, args.base_model / "config.json"):
        if not path.exists():
            raise FileNotFoundError(f"Required evaluation input is missing: {path}")
    if args.output.exists() and not args.dry_run:
        raise FileExistsError(f"Evaluation output already exists; choose a new path: {args.output}")

    retrieval_train = read_jsonl(args.retrieval_train, limit=2500)
    selected, filtered = _select_fresh_cases(
        external_test=args.external_test,
        prior_report=args.prior_report,
        evidence_train=args.evidence_train,
        retrieval_train=retrieval_train,
        samples_per_role=args.samples_per_role,
    )
    run_list = _make_run_list(selected)
    resume_rows: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    if args.resume_from:
        resume_path = args.resume_from.expanduser().resolve()
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume report does not exist: {resume_path}")
        resume_report = json.loads(resume_path.read_text(encoding="utf-8"))
        for old in resume_report.get("predictions", []) if isinstance(resume_report, dict) else []:
            if not isinstance(old, dict):
                continue
            key = _prediction_key(
                str(old.get("role_id", "")),
                str(old.get("repo", "")),
                str(old.get("pr_number", "")),
                str(old.get("file_path", "")),
            )
            if _resumable_prediction(old):
                resume_rows[key] = old
    resumable_run_cases = sum(
        _prediction_key(
            role_id,
            str(row["source"].get("repo", "")),
            str(row["source"].get("pr_number", "")),
            str(row["source"].get("file_path", "")),
        ) in resume_rows
        for role_id, row in run_list
    )
    sample_summary = {
        "samples_per_role": {role_id: len(rows) for role_id, rows in selected.items()},
        "total_unique_repo_pr": len({
            _repo_pr(row["source"])
            for rows in selected.values()
            for row in rows
        }),
        "excluded": filtered,
        "resume_source": str(args.resume_from) if args.resume_from else None,
        "resumable_cases": resumable_run_cases,
        "cases_to_generate": len(run_list) - resumable_run_cases,
        "run_preview": [
            {
                "role_id": role_id,
                "repo": row["source"].get("repo", ""),
                "pr_number": row["source"].get("pr_number", ""),
                "file_path": row["source"].get("file_path", ""),
            }
            for role_id, row in run_list[:5]
        ],
    }
    if args.dry_run:
        print(json.dumps(sample_summary, ensure_ascii=False, indent=2))
        return 0

    # Heavy imports and model loading begin only after all data and overlap checks pass.
    import torch

    from prguard.local_model import generate_review, load_local_model

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing to run the 50-case model evaluation on CPU.")
    for role_id in ROLE_IDS:
        adapter_root = args.legacy_adapter_root if role_id in LEGACY_ROLE_IDS else args.selected_adapter_root
        if not (adapter_root / role_id / "adapter_config.json").is_file():
            raise FileNotFoundError(f"Missing adapter configuration for {role_id}: {adapter_root / role_id}")

    print("Loading Qwen3-1.7B and current mixed Adapter route…", flush=True)
    tokenizer, model = load_local_model(
        str(args.base_model),
        str(args.selected_adapter_root),
        legacy_adapter_root=str(args.legacy_adapter_root),
        legacy_role_ids=LEGACY_ROLE_IDS,
    )
    training_examples = retrieval_train

    def generate(**kwargs: Any) -> str:
        return generate_review(
            tokenizer,
            model,
            system_prompt=kwargs["system_prompt"],
            user_prompt=kwargs["user_prompt"],
            adapter_name=kwargs.get("adapter_name"),
            max_new_tokens=args.max_new_tokens,
            deterministic=True,
        )

    with tempfile.TemporaryDirectory(prefix="prguard-reference-coverage-") as temporary:
        store = ConversationStore(Path(temporary) / "coverage.sqlite3")
        checkpointer, connection = create_sqlite_checkpointer(Path(temporary) / "graph-checkpoint.sqlite3")
        graph_lock = threading.RLock()
        agent = ReviewAgentGraph(
            generate=generate,
            training_examples=training_examples,
            conversation_store=store,
            checkpointer=checkpointer,
            execution_lock=graph_lock,
        )
        predictions: list[dict[str, Any]] = []
        try:
            for index, (role_id, row) in enumerate(run_list, 1):
                source = row["source"]
                reuse_key = _prediction_key(
                    role_id,
                    str(source.get("repo", "")),
                    str(source.get("pr_number", "")),
                    str(source.get("file_path", "")),
                )
                previous = resume_rows.get(reuse_key)
                if previous is not None:
                    reused = dict(previous)
                    reused["case_id"] = f"N{index:03d}"
                    predictions.append(reused)
                    print(
                        f"Reused {index}/{len(run_list)}: {role_id} "
                        f"{source.get('repo')}#{source.get('pr_number')} "
                        f"({reused.get('validation', {}).get('status')})",
                        flush=True,
                    )
                    continue
                issue = f"Repository: {source.get('repo', '')}\nFile: {source.get('file_path', '')}"
                record = {
                    "case_id": f"N{index:03d}",
                    "role_id": role_id,
                    "route": "legacy_by_role" if role_id in LEGACY_ROLE_IDS else "selected_evidence_adapter",
                    "repo": source.get("repo", ""),
                    "pr_number": str(source.get("pr_number", "")),
                    "file_path": source.get("file_path", ""),
                    "human_reference_comment": source.get("review_comment", ""),
                    "weak_line_number": source.get("line_number"),
                    "gold_evidence_line": source.get("evidence_line"),
                }
                try:
                    response_state = agent.invoke({
                        "conversation_id": f"reference-coverage-{index:03d}",
                        "mcp_enabled": False,
                        "issue": issue,
                        "diff": row["raw_code"],
                        "current_message": "Review this change for a concrete, evidence-supported issue. If none is established, abstain.",
                        "conversation_history": [],
                        "selected_role_ids": [role_id],
                        "evidence_aware": True,
                        "legacy_role_ids": list(LEGACY_ROLE_IDS),
                        "tone_mode": "中性专业",
                        "repo_root": "",
                    })
                    results = response_state.get("results", [])
                    if not results:
                        raise RuntimeError(f"Graph returned no review result for sample {index} ({role_id}).")
                    result = results[0]
                    validation = result.get("validation", {})
                    predicted_line = _predicted_line_from_validation(
                        validation, row["raw_code"], str(source.get("file_path", ""))
                    )
                    record.update({
                        "model_response": result.get("response", ""),
                        "submitted_diff": row["raw_code"],
                        "validation": validation,
                        "evidence_anchor_matches_gold": _line_matches_gold(
                            predicted_line, source.get("evidence_line")
                        ),
                        "agent_trace": response_state.get("agent_trace", []),
                        "tool_trace": result.get("tool_trace", []),
                        "quality_status": result.get("quality_status", ""),
                        "correction_count": result.get("correction_count", 0),
                        "quality_trace": result.get("quality_trace", []),
                        "revision_history": result.get("revision_history", []),
                        "judge_result": result.get("judge_result", {}),
                    })
                except Exception as exc:
                    record.update({
                        "model_response": "",
                        "validation": {"status": "run_error", "error": f"{type(exc).__name__}: {exc}"[:400]},
                        "evidence_anchor_matches_gold": False,
                        "agent_trace": [],
                        "tool_trace": [],
                        "run_error": f"{type(exc).__name__}: {exc}"[:400],
                    })
                predictions.append(record)
                print(
                    f"Completed {index}/{len(run_list)}: {role_id} "
                    f"{source.get('repo')}#{source.get('pr_number')} "
                    f"({record.get('validation', {}).get('status')})",
                    flush=True,
                )
        finally:
            connection.close()

    report = {
        "benchmark": "CRC-PY fresh test PR reference-comment coverage",
        "metric_definition": "The saved predictions can be replayed through the Google Gemini reference-coverage Judge after generation; labels are full/partial/none/not_assessable. This is reference-comment coverage, not verified semantic defect accuracy.",
        "current_route": {
            "selected_adapter_roles": [role_id for role_id in ROLE_IDS if role_id not in LEGACY_ROLE_IDS],
            "legacy_adapter_roles": list(LEGACY_ROLE_IDS),
            "base_model": str(args.base_model),
            "evidence_gate": True,
            "langgraph": True,
            "mcp": "disabled for this benchmark because only a single-file diff is available and the original repository snapshot is not included",
            "long_term_memory": "empty for isolated benchmark cases",
        },
        "data": {
            **sample_summary,
            "previous_sample_excluded": True,
            "training_repo_pr_overlap": 0,
            "issue_description_available": False,
            "full_repository_snapshot_available": False,
        },
        "semantic_accuracy_claimed": False,
        "resumed_from": str(args.resume_from) if args.resume_from else None,
        "predictions": predictions,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(predictions)} current-route predictions to {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
