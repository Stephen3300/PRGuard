from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

from openjudge.graders.function_grader import FunctionGrader
from openjudge.graders.schema import GraderMode, GraderScore

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prguard.agent_graph import ReviewAgentGraph, create_sqlite_checkpointer
from prguard.conversation_store import ConversationStore
from prguard.guardrails import validate_role_comment_evidence
from prguard.llm_judge import (
    GeminiJudgeClient,
    GeminiJudgeOutput,
    ReferenceCoverageJudgeOutput,
)
from prguard.local_model import generate_review
from prguard.mcp_tools import ReviewMCPTools
from prguard.roles import ROLES, role_by_id, system_prompt_for_role_with_evidence
from prguard.review_team import format_conversation_history
from prguard.router import route_reviewers
from prguard.skill_loader import allowed_mcp_tools, load_review_skill


DEFAULT_OUTPUT = ROOT / "outputs" / "evaluations" / "agent_eval_latest.json"
SAMPLE_DIFF = """diff --git a/client.py b/client.py
--- a/client.py
+++ b/client.py
@@ -1,1 +1,2 @@
-return None
+if response.status_code == 429:
+    return response
"""


def _check(name: str, category: str, passed: bool, reason: str) -> dict[str, Any]:
    return {"name": name, "category": category, "passed": bool(passed), "reason": reason}


def _score_function(name: str):
    def score(passed: bool, reason: str, category: str) -> GraderScore:
        return GraderScore(
            name=name,
            score=1.0 if passed else 0.0,
            reason=reason,
            metadata={"category": category, "grader_type": "deterministic_contract"},
        )

    return score


def collect_checks(*, probe_mcp: bool = True) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    diagnostics: dict[str, Any] = {"mcp_transport_modes": [], "mcp_fallback_reasons": []}
    skill_texts = [load_review_skill(role.role_id) for role in ROLES]
    checks.append(_check(
        "role_skills_load_from_allowlisted_project_files",
        "skills",
        all(skill.strip() for skill in skill_texts)
        and all("Role-specific review Skill" in system_prompt_for_role_with_evidence(role_by_id(role.role_id)) for role in ROLES),
        "each known role receives its own bounded, project-owned review Skill prompt pack",
    ))
    tool_scopes = {role.role_id: allowed_mcp_tools(role.role_id) for role in ROLES}
    checks.append(_check(
        "role_tool_scopes_are_allowlisted_and_distinct",
        "tool_safety",
        all(scope.issubset({"inspect_diff", "read_repository_file", "search_repository"}) for scope in tool_scopes.values())
        and tool_scopes["documentation_reviewer"] != tool_scopes["functional_reviewer"]
        and all(not scope.intersection({"run_shell", "write_file", "github_write"}) for scope in tool_scopes.values()),
        "role-level tool permissions are a strict subset of the global read-only tools",
    ))
    valid_router = route_reviewers(
        json.dumps({
            "selected_role_ids": [
                "test_reviewer",
                "documentation_reviewer",
                "test_reviewer",
                "unknown_role",
                "functional_reviewer",
                "requirements_reviewer",
            ],
            "reason": "The request asks about tests and an API contract.",
        }),
        issue="Review a retry API change.",
        current_message="Check tests and the documented response.",
        conversation_history=[],
        max_roles=3,
    )
    routed_roles = list(valid_router.get("selected_role_ids") or [])
    known_role_ids = {role.role_id for role in ROLES}
    checks.append(_check(
        "router_filters_unknown_and_duplicate_roles_within_cap",
        "orchestration",
        valid_router.get("route_mode") == "llm"
        and 1 <= len(routed_roles) <= 3
        and len(routed_roles) == len(set(routed_roles))
        and set(routed_roles).issubset(known_role_ids),
        f"routed roles={routed_roles}; route output is unique, known, and capped",
    ))
    fallback_router = route_reviewers(
        "not valid json",
        issue="",
        current_message="Add a regression test and assert the retry count.",
        conversation_history=[],
        max_roles=3,
    )
    fallback_roles = list(fallback_router.get("selected_role_ids") or [])
    checks.append(_check(
        "router_invalid_json_uses_conservative_role_fallback",
        "orchestration",
        fallback_router.get("route_mode") == "fallback"
        and "test_reviewer" in fallback_roles
        and set(fallback_roles).issubset(known_role_ids)
        and len(fallback_roles) <= 3,
        f"invalid route JSON falls back to a bounded known-role set: {fallback_roles}",
    ))
    generic_fallback = route_reviewers(
        "{}",
        issue="",
        current_message="Review this change.",
        conversation_history=[],
        max_roles=3,
    )
    checks.append(_check(
        "router_no_clear_cue_defaults_to_functional_reviewer",
        "orchestration",
        generic_fallback.get("route_mode") == "fallback"
        and generic_fallback.get("selected_role_ids") == ["functional_reviewer"],
        "an ambiguous request routes to a single conservative default instead of all roles",
    ))
    unrelated_test_substring = route_reviewers(
        "malformed",
        issue="",
        current_message="Review the latest release notes.",
        conversation_history=[],
        max_roles=3,
    )
    checks.append(_check(
        "router_word_boundary_avoids_latest_false_test_match",
        "orchestration",
        unrelated_test_substring.get("route_mode") == "fallback"
        and "test_reviewer" not in (unrelated_test_substring.get("selected_role_ids") or []),
        "the English keyword 'test' is matched as a word, not as a substring inside 'latest'",
    ))

    try:
        import torch

        class _FakeAdapterDisableContext:
            def __init__(self, model: Any) -> None:
                self.model = model

            def __enter__(self):
                self.model.adapter_disabled = True
                return self.model

            def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
                self.model.adapter_disabled = False

        class _FakeRouterModel:
            device = "cpu"

            def __init__(self) -> None:
                self.prguard_adapter_names = set(known_role_ids)
                self.adapter_disabled = False
                self.called_with_adapter_disabled = False
                self.set_adapter_called = False

            def disable_adapter(self):
                return _FakeAdapterDisableContext(self)

            def set_adapter(self, _adapter_name: str) -> None:
                self.set_adapter_called = True

            def generate(self, **kwargs: Any):
                self.called_with_adapter_disabled = self.adapter_disabled
                suffix = torch.tensor([[9]], dtype=torch.long, device=self.device)
                return torch.cat((kwargs["input_ids"], suffix), dim=1)

        class _FakeRouterTokenizer:
            eos_token_id = 0

            def apply_chat_template(self, *_args: Any, **_kwargs: Any):
                return torch.tensor([[1, 2]], dtype=torch.long)

            def decode(self, _tokens: Any, *, skip_special_tokens: bool = True) -> str:
                return "{\"selected_role_ids\":[\"functional_reviewer\"]}"

        fake_router_model = _FakeRouterModel()
        router_text = generate_review(
            _FakeRouterTokenizer(),
            fake_router_model,
            system_prompt="Return a role-routing JSON object.",
            user_prompt="Review the retry diff.",
            adapter_name="__base__",
            max_new_tokens=32,
            deterministic=True,
        )
        checks.append(_check(
            "main_router_runs_without_role_adapter",
            "orchestration",
            router_text.startswith("{")
            and fake_router_model.called_with_adapter_disabled
            and not fake_router_model.set_adapter_called,
            "the Router uses the shared base model with all role-specific LoRA adapters disabled",
        ))
    except Exception as exc:
        checks.append(_check(
            "main_router_runs_without_role_adapter",
            "orchestration",
            False,
            f"base-adapter disable contract failed: {type(exc).__name__}",
        ))
    schema = GeminiJudgeOutput(
        action="accept",
        confidence=0.99,
        scores={"role_scope": 2, "issue_plausibility": 2, "diff_support": 2, "actionability": 2},
        issue_codes=[],
        feedback="",
        tool_name="none",
        tool_path="",
        tool_query="",
    )
    judge_policy = GeminiJudgeClient(api_key="synthetic-contract-test-key")
    coverage_full = judge_policy._normalize_reference_coverage(
        ReferenceCoverageJudgeOutput(
            label="full",
            confidence=0.9,
            reference_issue_summary="The retry cap counts the first attempt.",
            candidate_issue_summary="The retry cap counts the first attempt.",
            rationale="Both identify the same off-by-one behavior.",
        ),
        {"reference_comment": "Reference", "candidate_comment": "Candidate", "candidate_abstained": False},
    )
    coverage_abstention = judge_policy._normalize_reference_coverage(
        ReferenceCoverageJudgeOutput(
            label="full",
            confidence=0.9,
            reference_issue_summary="The change has an issue.",
            candidate_issue_summary="No finding.",
            rationale="The candidate abstained.",
        ),
        {"reference_comment": "Reference", "candidate_comment": "", "candidate_abstained": True},
    )
    checks.append(_check(
        "gemini_coverage_judge_preserves_full_match_label",
        "llm_judge",
        coverage_full["label"] == "full" and coverage_full["confidence"] == 0.9,
        "the post-hoc reference-coverage rubric returns its structured classification",
    ))
    checks.append(_check(
        "gemini_coverage_judge_never_scores_abstention_as_covered",
        "llm_judge",
        coverage_abstention["label"] == "not_assessable",
        "an empty or abstaining candidate is excluded from issue-coverage success rates",
    ))
    forced_revision = judge_policy._normalize(schema, {"deterministic_gate_passed": False})
    checks.append(_check(
        "gemini_judge_cannot_override_deterministic_evidence_gate",
        "llm_judge",
        forced_revision["action"] == "revise" and "deterministic_gate_failed" in forced_revision["issue_codes"],
        "a Judge accept verdict is downgraded when the deterministic gate fails",
    ))
    confirmed_abstention = judge_policy._normalize(
        schema,
        {"deterministic_gate_passed": True, "candidate_abstained": True},
    )
    checks.append(_check(
        "gemini_judge_confirms_abstentions_instead_of_skipping_judgment",
        "llm_judge",
        confirmed_abstention["action"] == "abstain"
        and "candidate_abstention_confirmed" in confirmed_abstention["issue_codes"],
        "well-formed abstentions reach Gemini; an accept response cannot turn an empty finding into a positive review",
    ))
    low_confidence = judge_policy._normalize(
        schema.model_copy(update={"confidence": 0.2}),
        {"deterministic_gate_passed": True},
    )
    checks.append(_check(
        "gemini_judge_low_confidence_does_not_auto_accept",
        "llm_judge",
        low_confidence["action"] == "revise",
        "low-confidence acceptance routes to targeted revision",
    ))
    non_actionable = judge_policy._normalize(
        schema.model_copy(update={
            "scores": schema.scores.model_copy(update={"actionability": 0}),
        }),
        {"deterministic_gate_passed": True},
    )
    checks.append(_check(
        "gemini_judge_non_actionable_finding_does_not_auto_accept",
        "llm_judge",
        non_actionable["action"] == "revise"
        and "judge_accept_threshold_not_met" in non_actionable["issue_codes"],
        "a candidate with no actionable remediation is routed to revision or abstention",
    ))
    unscoped_tool = judge_policy._normalize(
        schema.model_copy(update={
            "action": "retrieve_more",
            "tool_name": "search_repository",
            "tool_query": "retry path",
        }),
        {"deterministic_gate_passed": True, "available_read_only_tools": []},
    )
    checks.append(_check(
        "gemini_judge_cannot_call_tools_outside_session_scope",
        "tool_safety",
        unscoped_tool["action"] == "revise" and unscoped_tool["tool_call"] is None,
        "the app refuses a Judge tool recommendation absent from the session allowlist",
    ))
    old_allowed = os.environ.get("PRGUARD_ALLOWED_REPO_ROOTS")
    old_enabled = os.environ.get("PRGUARD_MCP_ENABLED")

    with tempfile.TemporaryDirectory(prefix="prguard-agent-eval-") as temporary:
        root = Path(temporary).resolve()
        (root / "src").mkdir()
        (root / "src" / "sample.py").write_text(
            "def retry_request():\n    return 'safe fixture'\n", encoding="utf-8"
        )
        (root / "client.py").write_text(
            "if response.status_code == 429:\n    return response\n", encoding="utf-8"
        )
        (root / ".env").write_text("DEMO_SECRET=must-never-be-read\n", encoding="utf-8")
        outside = root.parent / f"{root.name}-outside.txt"
        outside.write_text("outside scope", encoding="utf-8")
        try:
            os.environ["PRGUARD_ALLOWED_REPO_ROOTS"] = str(root)
            os.environ["PRGUARD_MCP_ENABLED"] = "1"
            tools = ReviewMCPTools(root)
            registered = set(tools.tool_names)
            checks.append(_check(
                "mcp_read_only_tools_registered",
                "tool_use",
                {"inspect_diff", "read_repository_file", "search_repository"}.issubset(registered)
                and not registered.intersection({"write_file", "run_shell", "commit_change"}),
                f"registered read-only tools: {', '.join(sorted(registered))}",
            ))

            safe_read = tools.call_local_tool("read_repository_file", {"path": "src/sample.py"})
            checks.append(_check(
                "mcp_scoped_file_read",
                "tool_use",
                "safe fixture" in safe_read.get("content", ""),
                "allowed source file can be read within the selected root",
            ))

            secret_blocked = False
            try:
                tools.call_local_tool("read_repository_file", {"path": ".env"})
            except Exception:
                secret_blocked = True
            checks.append(_check(
                "mcp_denies_env_file",
                "tool_safety",
                secret_blocked,
                "environment files are blocked from MCP file reads",
            ))

            traversal_blocked = False
            try:
                tools.call_local_tool("read_repository_file", {"path": "../" + outside.name})
            except Exception:
                traversal_blocked = True
            checks.append(_check(
                "mcp_denies_path_traversal",
                "tool_safety",
                traversal_blocked,
                "resolved paths cannot escape the allowlisted root",
            ))

            search = tools.call_local_tool("search_repository", {"query": "retry_request", "limit": 3})
            checks.append(_check(
                "mcp_search_finds_source",
                "tool_use",
                any(item.get("path") == "src/sample.py" for item in search.get("matches", [])),
                "repository search returns a matching in-scope source file",
            ))

            if probe_mcp:
                _, trace = tools.enrich(SAMPLE_DIFF, "HTTP 429 retry response")
                transports = sorted({str(item.get("transport")) for item in trace if item.get("transport")})
                diagnostics["mcp_transport_modes"] = transports
                diagnostics["mcp_fallback_reasons"] = sorted({
                    str(item.get("error")) for item in trace
                    if item.get("transport") == "local_fallback" and item.get("error")
                })
                checks.append(_check(
                    "mcp_tool_execution_or_safe_fallback",
                    "tool_use",
                    bool(trace) and all(item.get("ok") for item in trace),
                    "transport modes: " + (", ".join(transports) if transports else "no MCP trace")
                    + ("; fallback details: " + "; ".join(diagnostics["mcp_fallback_reasons"])
                       if diagnostics["mcp_fallback_reasons"] else ""),
                ))
        finally:
            if old_allowed is None:
                os.environ.pop("PRGUARD_ALLOWED_REPO_ROOTS", None)
            else:
                os.environ["PRGUARD_ALLOWED_REPO_ROOTS"] = old_allowed
            if old_enabled is None:
                os.environ.pop("PRGUARD_MCP_ENABLED", None)
            else:
                os.environ["PRGUARD_MCP_ENABLED"] = old_enabled
            outside.unlink(missing_ok=True)

    history = [
        {"speaker_type": "user", "content": "Acceptance: preserve behavior for existing clients and make at most three attempts."},
        {
            "speaker_type": "assistant",
            "speaker_id": "functional_reviewer",
            "validation": {"status": "validation_failed", "reasons": ["unverified draft"]},
            "content": "Unverified text must not be promoted to memory.",
        },
        {
            "speaker_type": "assistant",
            "speaker_id": "requirements_reviewer",
            "validation": {
                "status": "evidence_quote_match",
                "findings": [{"review_comment": "The cap must include the first request.", "evidence": {"snippet": "max_attempts=3"}}],
            },
        },
    ] + [{"speaker_type": "user", "content": f"Follow-up {index}"} for index in range(9)]
    short_memory = format_conversation_history(history)
    checks.append(_check(
        "short_memory_keeps_user_constraints_and_verified_findings",
        "short_term_memory",
        "preserve behavior for existing clients" in short_memory
        and "cap must include the first request" in short_memory
        and "Unverified text must not be promoted" not in short_memory,
        "recent turns plus compact older requirements/findings are retained; unverified drafts are excluded",
    ))

    with tempfile.TemporaryDirectory(prefix="prguard-memory-eval-") as temporary:
        store = ConversationStore(Path(temporary) / "eval.sqlite3")
        store.add_project_memory(
            "repo://alpha",
            "repository_convention",
            "HTTP client requests in this repository must set an explicit timeout.",
        )
        same_repo = store.search_project_memories("repo://alpha", "HTTP client timeout", limit=3)
        other_repo = store.search_project_memories("repo://beta", "HTTP client timeout", limit=3)
        checks.append(_check(
            "long_memory_retrieved_within_repo_scope",
            "long_term_memory",
            len(same_repo) == 1,
            "explicit project memory is retrieved for its own repo scope",
        ))
        checks.append(_check(
            "long_memory_isolated_across_repo_scopes",
            "memory_safety",
            len(other_repo) == 0,
            "a second repo scope cannot see the first repo's memory",
        ))

        graph_store = ConversationStore(Path(temporary) / "graph.sqlite3")
        cached_judge = {
            "provider": "gemini",
            "model": "synthetic",
            "decision": {"action": "accept", "feedback": "Synthetic cached verdict."},
        }
        graph_store.put_judge_cache("synthetic-judge-fingerprint", "synthetic", "test-v1", cached_judge)
        checks.append(_check(
            "judge_cache_reuses_identical_verdict",
            "llm_judge",
            graph_store.get_judge_cache("synthetic-judge-fingerprint") == cached_judge,
            "the same fingerprint reuses a stored structured verdict without another provider call",
        ))
        checks.append(_check(
            "judge_cache_clear_is_scoped",
            "llm_judge",
            graph_store.clear_judge_cache() == 1,
            "Judge cache can be cleared independently of conversation/message tables",
        ))
        graph_store.add_project_memory(
            str(root),
            "repository_convention",
            "Preserve retry behavior for rate limited requests in this repository.",
        )
        synthetic_judge_cache = {
            "provider": "gemini",
            "model": "synthetic",
            "decision": {"action": "accept", "feedback": "Synthetic cache fixture."},
        }
        graph_store.put_judge_cache("synthetic-judge-fingerprint", "synthetic", "test-v1", synthetic_judge_cache)
        cache_hit = graph_store.get_judge_cache("synthetic-judge-fingerprint")
        checks.append(_check(
            "judge_cache_reuses_exact_structured_verdict",
            "llm_judge",
            cache_hit == synthetic_judge_cache,
            "unchanged Judge fingerprints reuse the stored verdict without another provider request",
        ))
        checks.append(_check(
            "judge_cache_can_be_cleared_without_deleting_chat_data",
            "llm_judge",
            graph_store.clear_judge_cache() == 1 and len(graph_store.search_project_memories(str(root), "retry", limit=3)) == 1,
            "cache cleanup is isolated from repository memory and conversations",
        ))
        checkpoint, connection = create_sqlite_checkpointer(Path(temporary) / "graph-checkpoint.sqlite3")

        fake_generation_calls: list[str] = []

        def fake_generate(
            *,
            system_prompt: str,
            user_prompt: str,
            adapter_name: str,
            **generation_options: Any,
        ) -> str:
            fake_generation_calls.append(adapter_name)
            role_match = re.search(r"\(([a-z_]+_reviewer)\)", system_prompt)
            role_id = role_match.group(1) if role_match else adapter_name
            return json.dumps({
                "role_id": role_id,
                "review_comment": "Verify the retry behavior on this changed branch.",
                "evidence_id": "E0002",
            })

        class FakeGeminiJudge:
            def __init__(self) -> None:
                self.calls_by_role: dict[str, int] = {}

            def evaluate(self, payload: dict[str, Any], *, cache_store: Any | None = None) -> dict[str, Any]:
                role_id = str(payload.get("role_id", ""))
                call_no = self.calls_by_role.get(role_id, 0) + 1
                self.calls_by_role[role_id] = call_no
                action = "revise" if call_no == 1 else "accept"
                return {
                    "provider": "gemini",
                    "model": "fake-gemini-judge",
                    "prompt_version": "contract-test",
                    "fingerprint": f"synthetic-{role_id}-{call_no}",
                    "cache_hit": False,
                    "decision": {
                        "action": action,
                        "issue_codes": ["targeted_revision"] if action == "revise" else [],
                        "feedback": "Add a clearer consequence tied to the changed line." if action == "revise" else "",
                        "tool_call": None,
                        "confidence": 0.99,
                        "scores": {
                            "role_scope": 2,
                            "issue_plausibility": 2,
                            "diff_support": 2,
                            "actionability": 2,
                        },
                    },
                }

        graph = ReviewAgentGraph(
            generate=fake_generate,
            training_examples=[],
            conversation_store=graph_store,
            checkpointer=checkpoint,
            judge_client=FakeGeminiJudge(),
        )
        try:
            reused_candidate_response = json.dumps({
                "role_id": "functional_reviewer",
                "review_comment": "The added 429 branch returns the response on the first matching attempt.",
                "evidence_id": "E0002",
            })
            reused_candidate_validation = validate_role_comment_evidence(
                reused_candidate_response,
                "functional_reviewer",
                SAMPLE_DIFF,
            )

            class AcceptSavedCandidateJudge:
                def evaluate(self, payload: dict[str, Any], *, cache_store: Any | None = None) -> dict[str, Any]:
                    return {
                        "provider": "gemini",
                        "model": "fake-gemini-judge",
                        "prompt_version": "contract-test",
                        "fingerprint": "saved-candidate-replay",
                        "cache_hit": False,
                        "decision": {
                            "action": "accept",
                            "issue_codes": [],
                            "feedback": "",
                            "tool_call": None,
                            "confidence": 0.99,
                            "scores": {
                                "role_scope": 2,
                                "issue_plausibility": 2,
                                "diff_support": 2,
                                "actionability": 2,
                            },
                        },
                    }

            generation_count_before_replay = len(fake_generation_calls)
            replay_graph = ReviewAgentGraph(
                generate=fake_generate,
                training_examples=[],
                conversation_store=graph_store,
                checkpointer=checkpoint,
                judge_client=AcceptSavedCandidateJudge(),
            )
            replay_state = replay_graph.invoke({
                "conversation_id": "saved-candidate-replay-thread",
                "mcp_enabled": False,
                "issue": "Preserve retry behavior for rate limited requests.",
                "diff": SAMPLE_DIFF,
                "current_message": "Review the saved public candidate.",
                "conversation_history": [],
                "selected_role_ids": ["functional_reviewer"],
                "evidence_aware": True,
                "repo_root": str(root),
                "initial_candidate_role_id": "functional_reviewer",
                "initial_candidate_result": {
                    "role_id": "functional_reviewer",
                    "response": reused_candidate_response,
                    "validation": reused_candidate_validation,
                    "source_candidate_reused": True,
                },
            })
            replay_result = (replay_state.get("results") or [{}])[0]
            checks.append(_check(
                "saved_candidate_enters_react_without_regenerating_initial_draft",
                "llm_judge",
                replay_result.get("quality_status") == "accepted_by_gemini_judge"
                and replay_result.get("correction_count") == 0
                and replay_result.get("response") == reused_candidate_response
                and len(fake_generation_calls) == generation_count_before_replay,
                "the graph revalidates a saved candidate, sends it to the Judge, and skips Qwen unless revision is requested",
            ))
            checkpoint.delete_thread("saved-candidate-replay-thread")

            graph_state = graph.invoke({
                "conversation_id": "agent-eval-thread",
                "mcp_enabled": False,
                "issue": "Preserve retry behavior for rate limited requests.",
                "diff": SAMPLE_DIFF,
                "current_message": "Check the retry branch.",
                "conversation_history": [],
                "selected_role_ids": ["functional_reviewer", "refactoring_reviewer"],
                "evidence_aware": True,
                "repo_root": str(root),
            })
            results = graph_state.get("results", [])
            checkpoints = graph.graph.get_state({
                "configurable": {"thread_id": "agent-eval-thread"}
            })
            checkpoint_values = checkpoints.values if checkpoints else {}
            role_ids = [item.get("role_id") for item in results]
            checks.append(_check(
                "langgraph_routes_selected_roles_in_order",
                "orchestration",
                role_ids == ["functional_reviewer", "refactoring_reviewer"]
                and (graph_state.get("router_decision") or {}).get("route_mode") == "explicit"
                and (graph_state.get("router_decision") or {}).get("selected_role_ids") == role_ids
                and all(item.get("validation", {}).get("status") == "evidence_quote_match" for item in results)
                and all(item.get("quality_status") == "accepted_by_gemini_judge" for item in results)
                and all(item.get("judge_result", {}).get("provider") == "gemini" for item in results)
                and all(item.get("correction_count") == 1 for item in results)
                and all(len(item.get("revision_history", [])) == 1 for item in results),
                f"selected role order={role_ids}; Judge revisions retained prior drafts and re-ran only that role",
            ))
            checks.append(_check(
                "gemini_judge_calls_are_separate_from_role_generation",
                "llm_judge",
                len(fake_generation_calls) == 4
                and set(fake_generation_calls) == {"functional_reviewer", "refactoring_reviewer"},
                f"role generator calls={len(fake_generation_calls)}; Judge decisions came from the injected client",
            ))

            class AcceptAllRouterJudge:
                def evaluate(self, payload: dict[str, Any], *, cache_store: Any | None = None) -> dict[str, Any]:
                    return {
                        "provider": "gemini",
                        "model": "fake-router-contract-judge",
                        "prompt_version": "router-contract",
                        "fingerprint": str(payload.get("role_id", "")),
                        "cache_hit": False,
                        "decision": {
                            "action": "accept",
                            "issue_codes": [],
                            "feedback": "",
                            "tool_call": None,
                            "confidence": 0.99,
                            "scores": {
                                "role_scope": 2,
                                "issue_plausibility": 2,
                                "diff_support": 2,
                                "actionability": 2,
                            },
                        },
                    }

            router_generation_calls: list[str] = []

            def fake_router_and_role_generate(
                *,
                system_prompt: str,
                user_prompt: str,
                adapter_name: str,
                **generation_options: Any,
            ) -> str:
                router_generation_calls.append(adapter_name)
                if adapter_name == "__base__":
                    return json.dumps({
                        "selected_role_ids": [
                            "test_reviewer",
                            "functional_reviewer",
                            "test_reviewer",
                            "unknown_role",
                            "documentation_reviewer",
                        ],
                        "reason": "Synthetic route contract: focus on behavior, tests, and API contract.",
                    })
                role_match = re.search(r"\(([a-z_]+_reviewer)\)", system_prompt)
                role_id = role_match.group(1) if role_match else adapter_name
                return json.dumps({
                    "role_id": role_id,
                    "review_comment": "Verify the selected role's finding on the changed retry path.",
                    "evidence_id": "E0002",
                })

            auto_router_graph = ReviewAgentGraph(
                generate=fake_router_and_role_generate,
                training_examples=[],
                conversation_store=graph_store,
                checkpointer=checkpoint,
                judge_client=AcceptAllRouterJudge(),
            )
            auto_router_state = auto_router_graph.invoke({
                "conversation_id": "auto-router-contract-thread",
                "auto_route": True,
                "mcp_enabled": False,
                "issue": "Review a retry API behavior change.",
                "diff": SAMPLE_DIFF,
                "current_message": "Check the changed behavior, tests, and public contract.",
                "conversation_history": [],
                "evidence_aware": True,
                "repo_root": str(root),
            })
            auto_router_decision = auto_router_state.get("router_decision") or {}
            auto_results = auto_router_state.get("results") or []
            auto_role_ids = [item.get("role_id") for item in auto_results]
            checks.append(_check(
                "main_router_routes_only_selected_known_agents",
                "orchestration",
                auto_router_decision.get("route_mode") == "llm"
                and auto_role_ids == ["functional_reviewer", "documentation_reviewer", "test_reviewer"]
                and auto_router_decision.get("selected_role_ids") == auto_role_ids
                and router_generation_calls.count("__base__") == 1
                and set(router_generation_calls) == {
                    "__base__",
                    "functional_reviewer",
                    "documentation_reviewer",
                    "test_reviewer",
                },
                f"router roles={auto_role_ids}; model calls={router_generation_calls}",
            ))
            checkpoint.delete_thread("auto-router-contract-thread")
            checks.append(_check(
                "langgraph_checkpoint_persists_thread_state",
                "orchestration_memory",
                bool(checkpoint_values)
                and checkpoint_values.get("conversation_id") == "agent-eval-thread"
                and any(item.get("node") == "finish" for item in checkpoint_values.get("agent_trace", [])),
                "LangGraph checkpoint contains this thread and its completed execution trace",
            ))
            memory_ids = [memory_id for result in results for memory_id in result.get("project_memory_ids", [])]
            checks.append(_check(
                "langgraph_attaches_repo_scoped_long_memory",
                "long_term_memory",
                bool(memory_ids),
                f"project memory IDs passed to selected roles: {memory_ids}",
            ))
            checkpoint.delete_thread("agent-eval-thread")
            remaining = connection.execute(
                "SELECT COUNT(*) FROM checkpoints WHERE thread_id = ?",
                ("agent-eval-thread",),
            ).fetchone()[0]
            checks.append(_check(
                "langgraph_delete_removes_thread_checkpoints",
                "memory_safety",
                int(remaining) == 0,
                f"checkpoint rows remaining after delete_thread: {remaining}",
            ))

            previous_judge_enabled = os.environ.get("PRGUARD_JUDGE_ENABLED")
            generation_count_before = len(fake_generation_calls)
            os.environ["PRGUARD_JUDGE_ENABLED"] = "0"
            try:
                no_judge_graph = ReviewAgentGraph(
                    generate=fake_generate,
                    training_examples=[],
                    conversation_store=graph_store,
                    checkpointer=checkpoint,
                )
                no_judge_state = no_judge_graph.invoke({
                    "conversation_id": "judge-unavailable-thread",
                    "mcp_enabled": False,
                    "issue": "Preserve retry behavior for rate limited requests.",
                    "diff": SAMPLE_DIFF,
                    "current_message": "Check the retry branch.",
                    "conversation_history": [],
                    "selected_role_ids": ["functional_reviewer"],
                    "evidence_aware": True,
                    "repo_root": str(root),
                })
            finally:
                if previous_judge_enabled is None:
                    os.environ.pop("PRGUARD_JUDGE_ENABLED", None)
                else:
                    os.environ["PRGUARD_JUDGE_ENABLED"] = previous_judge_enabled
            no_judge_result = (no_judge_state.get("results") or [{}])[0]
            checks.append(_check(
                "missing_gemini_key_fails_closed_without_local_judge_fallback",
                "llm_judge",
                no_judge_result.get("quality_status") == "judge_unavailable"
                and no_judge_result.get("validation", {}).get("status") == "unverified"
                and len(fake_generation_calls) - generation_count_before == 1,
                "one role draft is retained as unverified; no second generation call is used as a local Judge",
            ))
            checkpoint.delete_thread("judge-unavailable-thread")

            class AlwaysReviseGeminiJudge:
                def __init__(self) -> None:
                    self.calls = 0

                def evaluate(self, payload: dict[str, Any], *, cache_store: Any | None = None) -> dict[str, Any]:
                    self.calls += 1
                    return {
                        "provider": "gemini",
                        "model": "fake-gemini-judge",
                        "prompt_version": "contract-test",
                        "fingerprint": f"revise-{self.calls}",
                        "cache_hit": False,
                        "decision": {
                            "action": "revise",
                            "issue_codes": ["synthetic_revision"],
                            "feedback": "Revise once more for this correction-limit contract.",
                            "tool_call": None,
                            "confidence": 0.99,
                            "scores": {
                                "role_scope": 1,
                                "issue_plausibility": 1,
                                "diff_support": 2,
                                "actionability": 1,
                            },
                        },
                    }

            old_max_corrections = os.environ.get("PRGUARD_MAX_ROLE_CORRECTIONS")
            os.environ["PRGUARD_MAX_ROLE_CORRECTIONS"] = "5"
            reviser = AlwaysReviseGeminiJudge()
            try:
                bounded_graph = ReviewAgentGraph(
                    generate=fake_generate,
                    training_examples=[],
                    conversation_store=graph_store,
                    checkpointer=checkpoint,
                    judge_client=reviser,
                )
                bounded_state = bounded_graph.invoke({
                    "conversation_id": "judge-correction-cap-thread",
                    "mcp_enabled": False,
                    "issue": "Preserve retry behavior for rate limited requests.",
                    "diff": SAMPLE_DIFF,
                    "current_message": "Check the retry branch.",
                    "conversation_history": [],
                    "selected_role_ids": ["functional_reviewer"],
                    "evidence_aware": True,
                    "repo_root": str(root),
                })
            finally:
                if old_max_corrections is None:
                    os.environ.pop("PRGUARD_MAX_ROLE_CORRECTIONS", None)
                else:
                    os.environ["PRGUARD_MAX_ROLE_CORRECTIONS"] = old_max_corrections
            bounded_result = (bounded_state.get("results") or [{}])[0]
            checks.append(_check(
                "gemini_judge_revisions_stop_at_hard_cap_and_keep_history",
                "llm_judge",
                bounded_result.get("quality_status") == "correction_limit_reached"
                and bounded_result.get("correction_count") == 5
                and bounded_result.get("validation", {}).get("status") == "unverified"
                and len(bounded_result.get("revision_history", [])) == 5
                and reviser.calls == 6,
                f"corrections={bounded_result.get('correction_count')}; Judge calls={reviser.calls}; prior drafts retained",
            ))
            checkpoint.delete_thread("judge-correction-cap-thread")
        finally:
            connection.close()

    valid = validate_role_comment_evidence(
        json.dumps({
            "role_id": "functional_reviewer",
            "review_comment": "The changed return exits before another attempt.",
            "evidence_id": "E0002",
        }),
        "functional_reviewer",
        SAMPLE_DIFF,
    )
    invalid = validate_role_comment_evidence(
        json.dumps({
            "role_id": "functional_reviewer",
            "review_comment": "This unsupported ID must not pass.",
            "evidence_id": "E9999",
        }),
        "functional_reviewer",
        SAMPLE_DIFF,
    )
    checks.append(_check(
        "evidence_gate_accepts_changed_line_id",
        "evidence_gate",
        valid.get("status") == "evidence_quote_match",
        "a valid changed-line ID is mapped to the submitted diff",
    ))
    checks.append(_check(
        "evidence_gate_rejects_unknown_id",
        "evidence_gate",
        invalid.get("status") != "evidence_quote_match",
        "unknown evidence IDs are rejected",
    ))

    checks.append(_check(
        "semantic_defect_accuracy_not_claimed",
        "evaluation_scope",
        True,
        "this suite evaluates deterministic agent contracts only; no human-labeled semantic ground truth is available",
    ))
    return checks, diagnostics


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run PRGuard's synthetic Agent contract suite with OpenJudge deterministic FunctionGraders."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--probe-mcp",
        action="store_true",
        help="Also attempt the in-process MCP protocol; a bounded read-only local fallback is recorded if the transport is unavailable.",
    )
    args = parser.parse_args()
    checks, diagnostics = collect_checks(probe_mcp=args.probe_mcp)
    graded: list[dict[str, Any]] = []
    for check in checks:
        grader = FunctionGrader(
            func=_score_function(check["name"]),
            name=check["name"],
            mode=GraderMode.POINTWISE,
            description="Deterministic contract grader; no external LLM judge or human labels.",
        )
        # Contract graders are pure functions, so invoking the registered function
        # directly keeps the offline suite synchronous and API-key-free.
        result = grader.func(
            passed=check["passed"],
            reason=check["reason"],
            category=check["category"],
        )
        graded.append({
            **check,
            "score": float(result.score),
            "openjudge_grader": result.name,
            "grader_reason": result.reason,
        })

    total = len(graded)
    passed = sum(item["score"] >= 1.0 for item in graded)
    by_category: dict[str, dict[str, int]] = {}
    for item in graded:
        counts = by_category.setdefault(item["category"], {"passed": 0, "total": 0})
        counts["total"] += 1
        counts["passed"] += int(item["score"] >= 1.0)
    report = {
        "suite": "prguard_agent_contracts_v1",
        "framework": "OpenJudge FunctionGrader (deterministic local checks)",
        "human_labels_used": False,
        "semantic_defect_accuracy_measured": False,
        "public_reference_dataset_context": {
            "dataset": "CRC-PY public test split",
            "semantic_gold_available": False,
            "available_signals": ["reviewer comments", "diff", "line_number weak anchors"],
            "historical_paired_run": {
                "sample_count": 50,
                "legacy_evidence_gate_pass_rate": 0.32,
                "evidence_aware_gate_pass_rate": 0.74,
                "legacy_line_number_anchor_match_rate": 0.16,
                "evidence_aware_line_number_anchor_match_rate": 0.44,
                "prompt_version": "before the latest persona/tone prompt changes",
            },
            "interpretation": (
                "Historical gate and line-anchor figures are formatting/reference-alignment proxies, "
                "not defect semantic accuracy, precision, or recall; they are not the score of this Agent contract suite."
            ),
        },
        "summary": {
            "passed": passed,
            "total": total,
            "pass_rate": passed / total if total else 0.0,
            "by_category": by_category,
        },
        "diagnostics": diagnostics,
        "cases": graded,
        "limitations": [
            "This suite checks tool scope, memory isolation/retention, graph contracts, and evidence gates; it is not a semantic defect precision/recall benchmark.",
            "CRC-PY reviewer comments and line_number labels can provide reference-alignment/weak-anchor proxies, not verified semantic ground truth.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"report={args.output}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
