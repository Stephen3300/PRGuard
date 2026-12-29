from __future__ import annotations

from pathlib import Path

from .data import PROJECT_ROOT


REVIEW_SKILL_DIR = PROJECT_ROOT / "data" / "skills"
KNOWN_ROLE_IDS = {
    "functional_reviewer",
    "refactoring_reviewer",
    "documentation_reviewer",
    "requirements_reviewer",
    "test_reviewer",
}
ROLE_TOOL_ALLOWLISTS: dict[str, frozenset[str]] = {
    "functional_reviewer": frozenset({"inspect_diff", "read_repository_file", "search_repository"}),
    "refactoring_reviewer": frozenset({"read_repository_file", "search_repository"}),
    "documentation_reviewer": frozenset({"read_repository_file", "search_repository"}),
    "requirements_reviewer": frozenset({"read_repository_file", "search_repository"}),
    "test_reviewer": frozenset({"inspect_diff", "read_repository_file", "search_repository"}),
}


def load_review_skill(role_id: str, *, skill_dir: Path | None = None) -> str:
    """Load one repository-owned review skill for a known role; user data is never a skill source."""
    if role_id not in KNOWN_ROLE_IDS:
        raise KeyError(f"Unknown review skill role: {role_id}")
    root = (skill_dir or REVIEW_SKILL_DIR).resolve()
    path = (root / f"{role_id}.md").resolve()
    if root not in path.parents or not path.is_file():
        return ""
    if path.stat().st_size > 12_000:
        raise ValueError(f"Review skill exceeds the 12 KB safety limit: {role_id}")
    return path.read_text(encoding="utf-8")[:8_000].strip()


def allowed_mcp_tools(role_id: str) -> frozenset[str]:
    if role_id not in ROLE_TOOL_ALLOWLISTS:
        raise KeyError(f"Unknown review role scope: {role_id}")
    return ROLE_TOOL_ALLOWLISTS[role_id]
