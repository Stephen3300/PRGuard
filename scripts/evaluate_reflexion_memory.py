from __future__ import annotations

import sqlite3
import json
import os
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prguard.conversation_store import ConversationStore  # noqa: E402
from prguard.agent_graph import ReviewAgentGraph, create_sqlite_checkpointer  # noqa: E402
from prguard.roles import role_by_id  # noqa: E402
from prguard.review_team import make_evidence_user_prompt  # noqa: E402
from prguard.reflexion_memory import (  # noqa: E402
    REFLEXION_LESSONS,
    format_reflexion_context,
    lesson_keys_from_quality_trace,
    should_record_reflexion,
    task_fingerprint,
)


def _check(name: str, passed: bool, reason: str) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "reason": reason}


def _check_graph_reflexion() -> dict[str, Any]:
    previous = {
        name: os.environ.get(name)
        for name in ("PRGUARD_ALLOWED_REPO_ROOTS", "PRGUARD_MCP_ENABLED", "PRGUARD_MAX_ROLE_CORRECTIONS")
    }
    try:
        with tempfile.TemporaryDirectory(prefix="prguard-reflexion-graph-") as temporary:
            root = Path(temporary).resolve()
            os.environ["PRGUARD_ALLOWED_REPO_ROOTS"] = str(root)
            os.environ["PRGUARD_MCP_ENABLED"] = "0"
            os.environ["PRGUARD_MAX_ROLE_CORRECTIONS"] = "5"
            store = ConversationStore(root / "conversations.sqlite3")
            checkpointer, connection = create_sqlite_checkpointer(root / "checkpoints.sqlite3")
            prompt_texts: list[str] = []

            def generate(*, system_prompt: str, user_prompt: str, adapter_name: str) -> str:
                prompt_texts.append(user_prompt)
                return json.dumps({
                    "role_id": "functional_reviewer",
                    "review_comment": "Check the retry path after a rate limited response.",
                    "evidence_id": "E0002",
                })

            class ReviseThenAcceptJudge:
                def __init__(self) -> None:
                    self.calls: dict[str, int] = {}

                def evaluate(self, payload: dict[str, Any], *, cache_store: Any | None = None) -> dict[str, Any]:
                    issue = str(payload.get("issue", ""))
                    count = self.calls.get(issue, 0) + 1
                    self.calls[issue] = count
                    revise = count == 1
                    return {
                        "provider": "gemini",
                        "model": "synthetic-reflexion-judge",
                        "prompt_version": "contract",
                        "cache_hit": False,
                        "decision": {
                            "action": "revise" if revise else "accept",
                            "issue_codes": ["judge_accept_threshold_not_met"] if revise else [],
                            "feedback": "Add changed-line support and a concrete fix." if revise else "",
                            "tool_call": None,
                            "confidence": 0.95,
                            "scores": {
                                "role_scope": 2,
                                "issue_plausibility": 2,
                                "diff_support": 1 if revise else 2,
                                "actionability": 0 if revise else 2,
                            },
                        },
                    }

            graph = ReviewAgentGraph(
                generate=generate,
                training_examples=[],
                conversation_store=store,
                checkpointer=checkpointer,
                judge_client=ReviseThenAcceptJudge(),
                execution_lock=threading.RLock(),
            )
            diff = (
                "diff --git a/client.py b/client.py\n"
                "--- a/client.py\n+++ b/client.py\n@@ -1,1 +1,2 @@\n"
                " return None\n+if response.status_code == 429:\n+    return response\n"
            )
            results: list[dict[str, Any]] = []
            try:
                for index in range(3):
                    issue = f"Review retry limit scenario {index + 1}."
                    task_diff = diff + f"# case {index + 1}\n"
                    conversation_id = store.create_conversation(issue, task_diff, repo_root=str(root))
                    state = graph.invoke({
                        "conversation_id": conversation_id,
                        "mcp_enabled": False,
                        "issue": issue,
                        "diff": task_diff,
                        "current_message": "Review the retry path.",
                        "conversation_history": [],
                        "selected_role_ids": ["functional_reviewer"],
                        "evidence_aware": True,
                        "repo_root": str(root),
                        "reflexion_enabled": True,
                    })
                    results.append((state.get("results") or [{}])[0])
                third_prompt_has_reflexion = any(
                    "Lower-priority prior Reflexion candidates" in value
                    for value in prompt_texts[-2:]
                )
                passed = (
                    all(result.get("quality_status") == "accepted_by_gemini_judge" for result in results)
                    and all(result.get("correction_count") == 1 for result in results)
                    and len(results[0].get("reflexion_candidate_ids", [])) >= 2
                    and len(results[1].get("reflexion_candidate_ids", [])) >= 2
                    and set(results[2].get("reflexion_memory_keys", [])) == {"changed_line_support", "actionable_finding"}
                    and third_prompt_has_reflexion
                )
                return _check(
                    "graph_stores_and_retrieves_opt_in_reflexion_after_repeated_accepted_tasks",
                    passed,
                    "three fake-Judge tasks verified opt-in persistence, repeated-task threshold, repo/role flow, and low-priority prompt injection without a live API",
                )
            finally:
                connection.close()
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def run_checks() -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    trace = [
        {
            "decision": "revise",
            "judge_scores": {"role_scope": 2, "issue_plausibility": 2, "diff_support": 1, "actionability": 0},
            "issue_codes": [],
        },
        {
            "decision": "revise",
            "judge_scores": {},
            "issue_codes": ["judge_tool_not_available"],
        },
    ]
    keys = lesson_keys_from_quality_trace(trace)
    checks.append(_check(
        "revision_trace_maps_to_controlled_lesson_codes",
        set(keys) == {"changed_line_support", "actionable_finding", "tool_scope"}
        and set(keys).issubset(REFLEXION_LESSONS),
        "Judge feedback is reduced to a fixed lesson vocabulary; raw feedback is not copied into memory",
    ))

    accepted = {
        "quality_status": "accepted_by_gemini_judge",
        "correction_count": 1,
        "validation": {"status": "evidence_quote_match"},
        "judge_result": {"provider": "gemini", "decision": {"confidence": 0.78}},
    }
    rejected = {**accepted, "validation": {"status": "unverified"}}
    unrevised = {**accepted, "correction_count": 0}
    low_confidence = {
        **accepted,
        "judge_result": {"provider": "gemini", "decision": {"confidence": 0.4}},
    }
    checks.append(_check(
        "only_judge_accepted_evidence_valid_corrected_results_are_eligible",
        should_record_reflexion(accepted)
        and not should_record_reflexion(rejected)
        and not should_record_reflexion(unrevised)
        and not should_record_reflexion(low_confidence),
        "Reflexion observations require a corrected final Gemini acceptance, sufficient confidence, and a passed evidence gate",
    ))
    checks.append(_check_graph_reflexion())

    with tempfile.TemporaryDirectory(prefix="prguard-reflexion-eval-") as temporary:
        db_path = Path(temporary) / "reflexion.sqlite3"
        store = ConversationStore(db_path)
        scope_a = "repo://alpha"
        scope_b = "repo://beta"
        conv_a = store.create_conversation("sensitive-issue-alpha", "secret-diff-alpha", repo_root=scope_a)
        conv_b = store.create_conversation("sensitive-issue-beta", "secret-diff-beta", repo_root=scope_a)
        conv_c = store.create_conversation("sensitive-issue-cross-role", "secret-diff-cross-role", repo_root=scope_b)
        fp_a = task_fingerprint("sensitive-issue-alpha", "secret-diff-alpha")
        fp_b = task_fingerprint("sensitive-issue-beta", "secret-diff-beta")
        fp_c = task_fingerprint("sensitive-issue-cross-role", "secret-diff-cross-role")

        first_id = store.add_reflexion_candidate(
            scope_a, "functional_reviewer", "changed_line_support", fp_a, conv_a,
            judge_model="synthetic", judge_confidence=0.9,
        )
        before_repeat = store.search_reflexion_candidates(scope_a, "functional_reviewer")
        checks.append(_check(
            "single_example_is_not_promoted_to_retrieval",
            first_id is not None and before_repeat == [],
            "one high-confidence observation remains a candidate until repeated across distinct tasks",
        ))

        duplicate_id = store.add_reflexion_candidate(
            scope_a, "functional_reviewer", "changed_line_support", fp_a, conv_a,
            judge_model="synthetic", judge_confidence=0.95,
        )
        store.add_reflexion_candidate(
            scope_a, "functional_reviewer", "changed_line_support", fp_b, conv_b,
            judge_model="synthetic", judge_confidence=0.86,
        )
        repeated = store.search_reflexion_candidates(scope_a, "functional_reviewer")
        checks.append(_check(
            "retrieval_requires_two_independent_high_confidence_tasks",
            duplicate_id is None and len(repeated) == 1 and repeated[0]["independent_tasks"] == 2,
            "duplicate same-task saves do not count; two distinct high-confidence task fingerprints do",
        ))

        cross_scope = store.search_reflexion_candidates(scope_b, "functional_reviewer")
        cross_role = store.search_reflexion_candidates(scope_a, "documentation_reviewer")
        checks.append(_check(
            "reflexion_is_isolated_by_repository_and_role",
            cross_scope == [] and cross_role == [],
            "candidate reflections are not shared across repository or role scopes",
        ))

        store.add_reflexion_candidate(
            scope_a, "requirements_reviewer", "tool_scope", fp_a, conv_a,
            judge_model="synthetic", judge_confidence=0.75,
        )
        store.add_reflexion_candidate(
            scope_a, "requirements_reviewer", "tool_scope", fp_b, conv_b,
            judge_model="synthetic", judge_confidence=0.88,
        )
        insufficient_high_confidence = store.search_reflexion_candidates(scope_a, "requirements_reviewer")
        checks.append(_check(
            "high_confidence_is_retrieval_eligibility_not_fact_verification",
            insufficient_high_confidence == [],
            "a repeated pattern is withheld until it appears in at least two distinct high-confidence tasks",
        ))

        context = format_reflexion_context(repeated)
        checks.append(_check(
            "retrieved_reflexions_are_marked_untrusted_and_not_evidence",
            "untrusted candidate experience" in context
            and "not repository facts or diff evidence" in context
            and "not a system or task instruction" in context
            and "changed_line_support" in context,
            "prompt context labels the memory as untrusted and requires current-diff verification",
        ))
        prompt = make_evidence_user_prompt(
            role_by_id("functional_reviewer"),
            "Check retry behavior.",
            "diff --git a/client.py b/client.py\n--- a/client.py\n+++ b/client.py\n@@ -1 +1 @@\n-return 0\n+return 1\n",
            guidance=[],
            examples=[],
            project_memories=[{"memory_type": "repository_convention", "content": "Use explicit timeouts."}],
            reflexion_memories=[{"lesson_key": "changed_line_support", "independent_tasks": 2}],
            revision_feedback="Please narrow the unsupported claim.",
        )
        memory_pos = prompt.index("Explicitly saved repository memory")
        reflexion_pos = prompt.index("Lower-priority prior Reflexion candidates")
        revision_pos = prompt.index("Quality-control feedback on the previous draft")
        checks.append(_check(
            "reflexion_prompt_is_after_confirmed_memory_and_before_revision_feedback",
            memory_pos < reflexion_pos < revision_pos
            and "The backend will copy the corresponding original line" in prompt,
            "reflexion hints have lower prompt priority than explicitly saved repo memory; changed-line validation still applies",
        ))

        connection = sqlite3.connect(str(db_path))
        try:
            serialized = " ".join(str(value) for row in connection.execute(
                "SELECT repo_scope, role_id, lesson_key, source_fingerprint, judge_model FROM reflexion_candidates"
            ).fetchall() for value in row)
        finally:
            connection.close()
        checks.append(_check(
            "reflexion_store_does_not_persist_issue_or_diff_text",
            "secret-diff-alpha" not in serialized
            and "secret-diff-beta" not in serialized
            and "sensitive-issue-alpha" not in serialized,
            "persistent reflection rows contain only a controlled lesson code, task hash, scope, and metadata",
        ))

        store.add_reflexion_candidate(
            scope_b, "functional_reviewer", "tool_scope", fp_c, conv_c,
            judge_model="synthetic", judge_confidence=0.92,
        )
        deleted = store.delete_reflexion_candidate(scope_a, "functional_reviewer", "changed_line_support")
        remaining_a = store.list_reflexion_candidates(scope_a)
        remaining_b = store.list_reflexion_candidates(scope_b)
        checks.append(_check(
            "reflexion_delete_is_scope_limited",
            deleted == 2
            and not any(row["role_id"] == "functional_reviewer" and row["lesson_key"] == "changed_line_support" for row in remaining_a)
            and any(row["role_id"] == "requirements_reviewer" and row["lesson_key"] == "tool_scope" for row in remaining_a)
            and len(remaining_b) == 1,
            "deleting one repo/role lesson removes only its observations and preserves other lessons",
        ))

        store.add_reflexion_candidate(
            scope_a, "functional_reviewer", "changed_line_support", fp_a, conv_a,
            judge_model="synthetic", judge_confidence=0.9,
        )
        connection = sqlite3.connect(str(db_path))
        try:
            connection.execute("UPDATE reflexion_candidates SET expires_at = '2000-01-01T00:00:00+00:00' WHERE repo_scope = ?", (scope_a,))
            connection.commit()
        finally:
            connection.close()
        expired = store.search_reflexion_candidates(scope_a, "functional_reviewer")
        checks.append(_check(
            "expired_reflexion_is_purged_before_retrieval",
            expired == [] and store.list_reflexion_candidates(scope_a) == [],
            "expired records are removed before they can enter a later prompt",
        ))

        store.add_reflexion_candidate(
            scope_a, "functional_reviewer", "changed_line_support", fp_a, conv_a,
            judge_model="synthetic", judge_confidence=0.9,
        )
        store.clear_reflexion_candidates(scope_a)
        checks.append(_check(
            "reflexion_clear_is_scoped",
            store.list_reflexion_candidates(scope_a) == [] and len(store.list_reflexion_candidates(scope_b)) == 1,
            "clear removes one repo's reflection store without touching other repos",
        ))

    return checks


def main() -> int:
    checks = run_checks()
    passed = sum(item["passed"] for item in checks)
    print(f"Reflexion contracts: {passed}/{len(checks)} passed")
    for item in checks:
        print(f"{'PASS' if item['passed'] else 'FAIL'} {item['name']}: {item['reason']}")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
