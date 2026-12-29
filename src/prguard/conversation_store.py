from __future__ import annotations

import json
import re
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

from .data import PROJECT_ROOT


DEFAULT_DB_PATH = PROJECT_ROOT / "outputs" / "conversations" / "prguard.sqlite3"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ConversationStore:
    """Local SQLite store for PR context and role-by-role chat history."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(str(self.db_path), timeout=20)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    issue TEXT NOT NULL,
                    diff TEXT NOT NULL,
                    repo_root TEXT NOT NULL DEFAULT '',
                    tone_mode TEXT NOT NULL DEFAULT '中性专业',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    sequence_no INTEGER NOT NULL,
                    speaker_type TEXT NOT NULL CHECK (speaker_type IN ('user', 'assistant', 'system')),
                    speaker_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    validation_json TEXT,
                    metadata_json TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE,
                    UNIQUE (conversation_id, sequence_no)
                );
                CREATE INDEX IF NOT EXISTS idx_messages_conversation_sequence
                    ON messages(conversation_id, sequence_no);
                CREATE INDEX IF NOT EXISTS idx_conversations_updated_at
                    ON conversations(updated_at DESC);
                CREATE TABLE IF NOT EXISTS project_memories (
                    memory_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    repo_scope TEXT NOT NULL,
                    memory_type TEXT NOT NULL,
                    content TEXT NOT NULL,
                    source_conversation_id TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (source_conversation_id)
                        REFERENCES conversations(id) ON DELETE SET NULL
                );
                CREATE INDEX IF NOT EXISTS idx_project_memories_scope
                    ON project_memories(repo_scope, created_at DESC);
                CREATE TABLE IF NOT EXISTS reflexion_candidates (
                    reflection_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    repo_scope TEXT NOT NULL,
                    role_id TEXT NOT NULL,
                    lesson_key TEXT NOT NULL,
                    source_fingerprint TEXT NOT NULL,
                    source_conversation_id TEXT NOT NULL,
                    judge_model TEXT NOT NULL DEFAULT '',
                    judge_confidence REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    FOREIGN KEY (source_conversation_id)
                        REFERENCES conversations(id) ON DELETE CASCADE,
                    UNIQUE (repo_scope, role_id, lesson_key, source_fingerprint)
                );
                CREATE INDEX IF NOT EXISTS idx_reflexion_scope_role_expiry
                    ON reflexion_candidates(repo_scope, role_id, expires_at);
                CREATE TABLE IF NOT EXISTS judge_cache (
                    fingerprint TEXT PRIMARY KEY,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    prompt_version TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    last_used_at TEXT NOT NULL
                );
                """
            )
            conversation_columns = {
                str(row["name"])
                for row in connection.execute("PRAGMA table_info(conversations)").fetchall()
            }
            if "repo_root" not in conversation_columns:
                connection.execute(
                    "ALTER TABLE conversations ADD COLUMN repo_root TEXT NOT NULL DEFAULT ''"
                )

    def create_conversation(
        self,
        issue: str,
        diff: str,
        *,
        title: str | None = None,
        tone_mode: str = "中性专业",
        repo_root: str = "",
    ) -> str:
        first_line = next(
            (line.strip() for line in (title or issue).splitlines() if line.strip()),
            "PR 评审对话",
        )
        conversation_id = uuid.uuid4().hex[:16]
        now = _now()
        with self._connect() as connection:
            connection.execute(
                """INSERT INTO conversations
                   (id, title, issue, diff, repo_root, tone_mode, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (conversation_id, first_line[:72], issue, diff, repo_root, tone_mode, now, now),
            )
        return conversation_id

    def list_conversations(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT c.id, c.title, c.updated_at,
                          COUNT(m.id) AS message_count
                   FROM conversations AS c
                   LEFT JOIN messages AS m ON m.conversation_id = c.id
                   GROUP BY c.id
                   ORDER BY c.updated_at DESC
                   LIMIT ?""",
                (max(1, min(limit, 500)),),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
        return dict(row) if row else None

    def update_tone(self, conversation_id: str, tone_mode: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "UPDATE conversations SET tone_mode = ?, updated_at = ? WHERE id = ?",
                (tone_mode, _now(), conversation_id),
            )

    def append_message(
        self,
        conversation_id: str,
        *,
        speaker_type: str,
        speaker_id: str,
        content: str,
        validation: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        if speaker_type not in {"user", "assistant", "system"}:
            raise ValueError(f"Unknown speaker type: {speaker_type}")
        now = _now()
        with self._connect() as connection:
            row = connection.execute(
                "SELECT COALESCE(MAX(sequence_no), -1) + 1 AS next_no FROM messages WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            sequence_no = int(row["next_no"])
            cursor = connection.execute(
                """INSERT INTO messages
                   (conversation_id, sequence_no, speaker_type, speaker_id,
                    content, validation_json, metadata_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    conversation_id,
                    sequence_no,
                    speaker_type,
                    speaker_id,
                    content,
                    json.dumps(validation, ensure_ascii=False) if validation is not None else None,
                    json.dumps(metadata, ensure_ascii=False) if metadata is not None else None,
                    now,
                ),
            )
            connection.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )
            return int(cursor.lastrowid)

    def get_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY sequence_no",
                (conversation_id,),
            ).fetchall()
        messages: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["validation"] = json.loads(item.pop("validation_json")) if item.get("validation_json") else None
            item["metadata"] = json.loads(item.pop("metadata_json")) if item.get("metadata_json") else None
            messages.append(item)
        return messages

    def get_judge_cache(self, fingerprint: str) -> dict[str, Any] | None:
        """Return a Judge result by exact input/model/prompt fingerprint."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT result_json FROM judge_cache WHERE fingerprint = ?",
                (fingerprint,),
            ).fetchone()
            if row is None:
                return None
            connection.execute(
                "UPDATE judge_cache SET last_used_at = ? WHERE fingerprint = ?",
                (_now(), fingerprint),
            )
        return json.loads(row["result_json"])

    def put_judge_cache(
        self,
        fingerprint: str,
        model: str,
        prompt_version: str,
        result: dict[str, Any],
        *,
        provider: str = "gemini",
    ) -> None:
        """Cache only the structured verdict; never store the source prompt or API key."""
        now = _now()
        with self._connect() as connection:
            connection.execute(
                """INSERT INTO judge_cache
                   (fingerprint, provider, model, prompt_version, result_json, created_at, last_used_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(fingerprint) DO UPDATE SET
                     provider = excluded.provider,
                     model = excluded.model,
                     prompt_version = excluded.prompt_version,
                     result_json = excluded.result_json,
                     last_used_at = excluded.last_used_at""",
                (
                    fingerprint,
                    provider,
                    model,
                    prompt_version,
                    json.dumps(result, ensure_ascii=False, separators=(",", ":")),
                    now,
                    now,
                ),
            )

    def clear_judge_cache(self) -> int:
        """Delete cached Judge verdicts without touching conversations or memories."""
        with self._connect() as connection:
            cursor = connection.execute("DELETE FROM judge_cache")
            return int(cursor.rowcount)

    def delete_conversation(self, conversation_id: str) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))

    def list_project_memories(self, repo_scope: str, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT memory_id, repo_scope, memory_type, content,
                          source_conversation_id, created_at
                   FROM project_memories WHERE repo_scope = ?
                   ORDER BY created_at DESC LIMIT ?""",
                (repo_scope, max(1, min(limit, 200))),
            ).fetchall()
        return [dict(row) for row in rows]

    def add_project_memory(
        self,
        repo_scope: str,
        memory_type: str,
        content: str,
        *,
        source_conversation_id: str | None = None,
    ) -> int:
        cleaned = "\n".join(line.rstrip() for line in str(content).splitlines()).strip()
        if not repo_scope.strip():
            raise ValueError("repo_scope must not be empty")
        if not cleaned or len(cleaned) > 1200:
            raise ValueError("Project memory must be between 1 and 1200 characters")
        if memory_type not in {"repository_convention", "accepted_decision", "technical_fact"}:
            raise ValueError(f"Unknown project memory type: {memory_type}")
        with self._connect() as connection:
            cursor = connection.execute(
                """INSERT INTO project_memories
                   (repo_scope, memory_type, content, source_conversation_id, created_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (repo_scope, memory_type, cleaned, source_conversation_id, _now()),
            )
            return int(cursor.lastrowid)

    def delete_project_memory(self, repo_scope: str, memory_id: int) -> None:
        with self._connect() as connection:
            connection.execute(
                "DELETE FROM project_memories WHERE repo_scope = ? AND memory_id = ?",
                (repo_scope, int(memory_id)),
            )

    def search_project_memories(
        self, repo_scope: str, query: str, limit: int = 3
    ) -> list[dict[str, Any]]:
        """Retrieve explicitly saved, repository-scoped long-term memories."""
        rows = self.list_project_memories(repo_scope, limit=200)
        query_terms = _memory_terms(query)
        if not query_terms:
            return rows[: max(1, min(limit, 10))]
        scored: list[tuple[int, int, dict[str, Any]]] = []
        for index, row in enumerate(rows):
            overlap = len(query_terms & _memory_terms(str(row.get("content", ""))))
            if overlap:
                scored.append((overlap, index, row))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [row for _, _, row in scored[: max(1, min(limit, 10))]]

    def add_reflexion_candidate(
        self,
        repo_scope: str,
        role_id: str,
        lesson_key: str,
        source_fingerprint: str,
        source_conversation_id: str,
        *,
        judge_model: str,
        judge_confidence: float,
        ttl_days: int = 90,
        max_observations_per_role: int = 300,
    ) -> int | None:
        """Store a bounded, non-factual reflection observation without PR text.

        The only stored lesson data is a controlled code plus a hash of the source
        task. Retrieval later requires repeated independent tasks and high Judge
        confidence; this never upgrades the item into trusted repository memory.
        """
        scope = str(repo_scope).strip()
        role = str(role_id).strip()
        lesson = str(lesson_key).strip()
        fingerprint = str(source_fingerprint).strip().lower()
        allowed_lessons = {
            "changed_line_support",
            "role_scope",
            "actionable_finding",
            "abstain_when_unsupported",
            "tool_scope",
        }
        if not scope or not role or lesson not in allowed_lessons:
            raise ValueError("Reflexion candidate requires a repository scope, role ID, and supported lesson key")
        if len(fingerprint) != 64 or any(char not in "0123456789abcdef" for char in fingerprint):
            raise ValueError("source_fingerprint must be a SHA-256 hex digest")
        confidence = float(judge_confidence)
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("judge_confidence must be between 0 and 1")
        if not source_conversation_id:
            raise ValueError("source_conversation_id is required")
        ttl = max(1, min(int(ttl_days), 365))
        cap = max(10, min(int(max_observations_per_role), 1000))
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat(timespec="seconds")
        expires_at = (now_dt + timedelta(days=ttl)).isoformat(timespec="seconds")
        with self._connect() as connection:
            connection.execute("DELETE FROM reflexion_candidates WHERE expires_at <= ?", (now,))
            cursor = connection.execute(
                """INSERT OR IGNORE INTO reflexion_candidates
                   (repo_scope, role_id, lesson_key, source_fingerprint,
                    source_conversation_id, judge_model, judge_confidence,
                    created_at, expires_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    scope,
                    role,
                    lesson,
                    fingerprint,
                    source_conversation_id,
                    str(judge_model)[:120],
                    confidence,
                    now,
                    expires_at,
                ),
            )
            rows = connection.execute(
                """SELECT reflection_id FROM reflexion_candidates
                   WHERE repo_scope = ? AND role_id = ?
                   ORDER BY created_at DESC, reflection_id DESC LIMIT ?""",
                (scope, role, cap),
            ).fetchall()
            keep_ids = {int(row["reflection_id"]) for row in rows}
            if keep_ids:
                placeholders = ",".join("?" for _ in keep_ids)
                connection.execute(
                    f"""DELETE FROM reflexion_candidates
                        WHERE repo_scope = ? AND role_id = ?
                          AND reflection_id NOT IN ({placeholders})""",
                    (scope, role, *sorted(keep_ids)),
                )
            return int(cursor.lastrowid) if cursor.rowcount else None

    def search_reflexion_candidates(
        self,
        repo_scope: str,
        role_id: str,
        *,
        limit: int = 2,
        min_confidence: float = 0.8,
        min_independent_tasks: int = 2,
    ) -> list[dict[str, Any]]:
        """Return repeated, high-confidence candidate lessons as untrusted hints."""
        scope = str(repo_scope).strip()
        role = str(role_id).strip()
        if not scope or not role:
            return []
        confidence = max(0.0, min(float(min_confidence), 1.0))
        examples = max(2, min(int(min_independent_tasks), 10))
        now = _now()
        with self._connect() as connection:
            connection.execute("DELETE FROM reflexion_candidates WHERE expires_at <= ?", (now,))
            rows = connection.execute(
                """SELECT lesson_key,
                          COUNT(DISTINCT source_fingerprint) AS independent_tasks,
                          MAX(judge_confidence) AS max_judge_confidence,
                          MAX(created_at) AS last_seen_at
                   FROM reflexion_candidates
                   WHERE repo_scope = ? AND role_id = ? AND judge_confidence >= ?
                   GROUP BY lesson_key
                   HAVING COUNT(DISTINCT source_fingerprint) >= ?
                   ORDER BY independent_tasks DESC, last_seen_at DESC
                   LIMIT ?""",
                (scope, role, confidence, examples, max(1, min(int(limit), 5))),
            ).fetchall()
        return [dict(row) for row in rows]

    def list_reflexion_candidates(self, repo_scope: str, *, limit: int = 100) -> list[dict[str, Any]]:
        """List scoped candidate lessons for the user's review and deletion UI."""
        scope = str(repo_scope).strip()
        if not scope:
            return []
        now = _now()
        with self._connect() as connection:
            connection.execute("DELETE FROM reflexion_candidates WHERE expires_at <= ?", (now,))
            rows = connection.execute(
                """SELECT role_id, lesson_key,
                          COUNT(DISTINCT source_fingerprint) AS independent_tasks,
                          MAX(judge_confidence) AS max_judge_confidence,
                          MAX(created_at) AS last_seen_at,
                          MIN(expires_at) AS earliest_expiry
                   FROM reflexion_candidates
                   WHERE repo_scope = ?
                   GROUP BY role_id, lesson_key
                   ORDER BY last_seen_at DESC
                   LIMIT ?""",
                (scope, max(1, min(int(limit), 200))),
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_reflexion_candidate(self, repo_scope: str, role_id: str, lesson_key: str) -> int:
        with self._connect() as connection:
            cursor = connection.execute(
                """DELETE FROM reflexion_candidates
                   WHERE repo_scope = ? AND role_id = ? AND lesson_key = ?""",
                (str(repo_scope).strip(), str(role_id).strip(), str(lesson_key).strip()),
            )
            return int(cursor.rowcount)

    def clear_reflexion_candidates(self, repo_scope: str) -> int:
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM reflexion_candidates WHERE repo_scope = ?",
                (str(repo_scope).strip(),),
            )
            return int(cursor.rowcount)


def _memory_terms(text: str) -> set[str]:
    terms: set[str] = set()
    for token in re.findall(r"[a-z0-9_./-]+|[\u4e00-\u9fff]+", text.casefold()):
        if token and "\u4e00" <= token[0] <= "\u9fff" and len(token) > 2:
            terms.update(token[index : index + 2] for index in range(len(token) - 1))
        elif len(token) > 1:
            terms.add(token)
    return terms

