from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prguard.llm_judge import (  # noqa: E402
    GeminiJudgeClient,
    GeminiJudgeOutput,
    JudgeUnavailableError,
    _safe_provider_error,
)


SYNTHETIC_DIFF = """diff --git a/retry.py b/retry.py
--- a/retry.py
+++ b/retry.py
@@ -1,4 +1,5 @@
 def request_with_retry(client, url, attempts):
     for _ in range(attempts):
         response = client.get(url)
+        return response
         if response.status_code != 429:
             return response
"""


def _offline_contract() -> dict[str, Any]:
    client = GeminiJudgeClient(api_key="offline-contract-only")
    valid = GeminiJudgeOutput(
        action="accept",
        confidence=0.9,
        scores={"role_scope": 2, "issue_plausibility": 2, "diff_support": 2, "actionability": 2},
        issue_codes=[],
        feedback="",
        tool_name="none",
        tool_path="",
        tool_query="",
    )
    gate_blocked = client._normalize(valid, {"deterministic_gate_passed": False})

    class FakeProviderError(Exception):
        code = 403

        def __str__(self) -> str:
            return "credential=DO_NOT_PRINT_THIS"

    safe_error = _safe_provider_error(FakeProviderError())
    checks = {
        "valid_structured_output_is_accepted": client._normalize(
            valid, {"deterministic_gate_passed": True}
        )["action"] == "accept",
        "deterministic_gate_cannot_be_overridden": gate_blocked["action"] == "revise",
        "provider_error_is_redacted": "DO_NOT_PRINT_THIS" not in safe_error and "HTTP 403" in safe_error,
    }
    return {"mode": "offline_contract", "api_called": False, "checks": checks, "passed": all(checks.values())}


def _load_local_env() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass


def _live_smoke(judge: GeminiJudgeClient) -> dict[str, Any]:
    payload = {
        "role_id": "functional_reviewer",
        "role_label": "Functional Reviewer",
        "role_scope": "Find concrete runtime behavior and boundary-condition issues.",
        "review_rules": ["Only report a problem supported by changed lines."],
        "issue": "Synthetic smoke test: keep the retry loop running until the attempt limit is reached.",
        "current_user_message": "Review this synthetic change for one concrete behavior issue.",
        "diff": SYNTHETIC_DIFF,
        "repository_context_untrusted": "",
        "draft_response": json.dumps(
            {
                "role_id": "functional_reviewer",
                "review_comment": "The return is inside the loop, so the first request exits before later attempts can run.",
                "evidence_id": "E0003",
            },
            ensure_ascii=False,
        ),
        "deterministic_validation": {"status": "evidence_quote_match", "check_scope": "synthetic_fixture"},
        "deterministic_gate_passed": True,
        "candidate_abstained": False,
        "available_read_only_tools": [],
        "corrections_used": 0,
        "correction_limit": 5,
    }
    result = judge.evaluate(payload)
    decision = result.get("decision") or {}
    return {
        "mode": "live_synthetic_smoke",
        "api_called": True,
        "provider": result.get("provider"),
        "model": result.get("model"),
        "structured_response_valid": decision.get("action") in {"accept", "revise", "retrieve_more", "abstain"},
        "decision": decision,
        "latency_ms": result.get("latency_ms"),
        "usage": result.get("usage", {}),
        "note": "Only a synthetic diff and synthetic candidate were sent; no API key or raw error body is printed.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Safely check PRGuard's Gemini Judge contract or send one synthetic request to Google."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--offline-contract", action="store_true", help="Run local schema/gate/error-redaction checks; no API call.")
    mode.add_argument("--live", action="store_true", help="Send one synthetic request to Gemini; requires explicit acknowledgements.")
    parser.add_argument(
        "--confirm-rotated-key",
        action="store_true",
        help="Confirm GEMINI_API_KEY was rotated after the previously exposed key; key is never printed.",
    )
    parser.add_argument(
        "--confirm-synthetic-data-send",
        action="store_true",
        help="Confirm the synthetic Issue/diff/candidate may be sent to Google Gemini.",
    )
    args = parser.parse_args()

    if args.offline_contract:
        result = _offline_contract()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["passed"] else 1

    if not args.confirm_rotated_key or not args.confirm_synthetic_data_send:
        parser.error("--live requires both --confirm-rotated-key and --confirm-synthetic-data-send.")
    _load_local_env()
    judge = GeminiJudgeClient.from_env()
    if judge is None:
        print(json.dumps({
            "mode": "live_synthetic_smoke",
            "api_called": False,
            "ok": False,
            "error": "Gemini Judge is not configured; set a newly rotated GEMINI_API_KEY and enable the Gemini provider.",
        }, ensure_ascii=False, indent=2))
        return 2
    try:
        result = _live_smoke(judge)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["structured_response_valid"] else 1
    except JudgeUnavailableError as exc:
        # JudgeUnavailableError contains only a sanitized status/exception class.
        print(json.dumps({"mode": "live_synthetic_smoke", "api_called": True, "ok": False, "error": str(exc)}, ensure_ascii=False, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
