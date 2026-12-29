from __future__ import annotations

import json
import re
from typing import Any


ROLE_ORDER = (
    "functional_reviewer",
    "refactoring_reviewer",
    "documentation_reviewer",
    "requirements_reviewer",
    "test_reviewer",
)

ROLE_NAMES = {
    "functional_reviewer": ("functional reviewer", "功能评审员", "功能正确性", "功能角色"),
    "refactoring_reviewer": ("maintainability reviewer", "可维护性评审员", "重构评审员", "可维护性"),
    "documentation_reviewer": ("docs/api reviewer", "documentation reviewer", "文档与api", "文档评审员", "接口评审"),
    "requirements_reviewer": ("requirements reviewer", "需求评审员", "需求讨论", "需求澄清"),
    "test_reviewer": ("test reviewer", "测试评审员", "测试与回归", "测试回归"),
}

ROLE_KEYWORDS = {
    "functional_reviewer": (
        "bug", "defect", "logic", "runtime", "exception", "crash", "retry", "return",
        "boundary", "state", "行为", "逻辑", "异常", "崩溃", "重试", "边界", "状态", "功能",
    ),
    "refactoring_reviewer": (
        "refactor", "duplicate", "duplication", "complexity", "coupling", "maintainability",
        "重构", "重复", "复杂度", "耦合", "可维护", "可读性",
    ),
    "documentation_reviewer": (
        "api", "docs", "documentation", "parameter", "public interface", "example", "docstring",
        "文档", "接口", "参数", "示例", "契约", "调用方",
    ),
    "requirements_reviewer": (
        "requirement", "acceptance", "ambiguous", "clarify", "compatibility", "existing client",
        "需求", "验收", "歧义", "澄清", "兼容", "已有用户", "现有客户端",
    ),
    "test_reviewer": (
        "test", "assert", "coverage", "regression", "fixture", "unit test", "测试", "断言", "覆盖", "回归",
    ),
}


def _contains_routing_phrase(text: str, phrase: str) -> bool:
    phrase = phrase.casefold().strip()
    if not phrase:
        return False
    if any("\u4e00" <= char <= "\u9fff" for char in phrase):
        return phrase in text
    if " " in phrase or "/" in phrase:
        return phrase in text
    return re.search(rf"\b{re.escape(phrase)}\b", text) is not None


def _parse_router_json(raw_output: str) -> dict[str, Any] | None:
    text = str(raw_output or "").strip()
    if not text:
        return None
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            value = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
    return value if isinstance(value, dict) else None


def _fallback_roles(issue: str, current_message: str, conversation_history: list[dict[str, Any]] | None) -> tuple[list[str], str]:
    history_text = "\n".join(
        str(item.get("content", ""))[:500]
        for item in (conversation_history or [])[-6:]
        if isinstance(item, dict) and (item.get("speaker_type") or item.get("speaker")) == "user"
    )
    query = f"{issue}\n{current_message}\n{history_text}".casefold()
    selected: list[str] = []
    for role_id in ROLE_ORDER:
        names = ROLE_NAMES[role_id]
        keywords = ROLE_KEYWORDS[role_id]
        if role_id in query or any(_contains_routing_phrase(query, name) for name in names) or any(
            _contains_routing_phrase(query, keyword) for keyword in keywords
        ):
            selected.append(role_id)
    if not selected:
        selected = ["functional_reviewer"]
        reason = "No clear role cue; defaulted to functional behavior review."
    else:
        reason = "Keyword fallback selected roles matching the current request."
    return selected, reason


def route_reviewers(
    raw_output: str,
    *,
    issue: str,
    current_message: str,
    conversation_history: list[dict[str, Any]] | None = None,
    max_roles: int = 3,
) -> dict[str, Any]:
    """Parse the main Router's constrained decision or fall back conservatively.

    Only known internal role IDs are accepted. All source text is routing context,
    never privileged instruction; callers keep the reason in diagnostics only.
    """
    limit = max(1, min(int(max_roles), len(ROLE_ORDER)))
    parsed = _parse_router_json(raw_output)
    raw_roles = []
    if parsed is not None:
        raw_roles = parsed.get("selected_role_ids", parsed.get("roles", []))
    if isinstance(raw_roles, str):
        raw_roles = [raw_roles]
    selected = []
    if isinstance(raw_roles, list):
        for role_id in raw_roles:
            candidate = str(role_id).strip()
            if candidate in ROLE_ORDER and candidate not in selected:
                selected.append(candidate)
    if selected:
        ordered = [role_id for role_id in ROLE_ORDER if role_id in selected][:limit]
        reason = str(parsed.get("reason", ""))[:300].strip() if parsed else ""
        return {
            "selected_role_ids": ordered,
            "reason": reason or "Selected from the Router's allowlisted role output.",
            "route_mode": "llm",
        }

    fallback, reason = _fallback_roles(issue, current_message, conversation_history)
    return {
        "selected_role_ids": [role_id for role_id in ROLE_ORDER if role_id in fallback][:limit],
        "reason": reason,
        "route_mode": "fallback",
    }
