from __future__ import annotations

import os
import re
import threading
from pathlib import Path
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

from .conversation_store import ConversationStore, DEFAULT_DB_PATH
from .agent_graph import ReviewAgentGraph, create_sqlite_checkpointer
from .data import load_examples
from .llm_judge import GeminiJudgeClient
from .local_model import generate_review, load_local_model
from .mcp_tools import resolve_allowed_repo_root
from .roles import ROLES, TONE_MODES, role_by_id
from .reflexion_memory import REFLEXION_LESSONS
from .voice_ui import role_voice_card_html


ROOT = Path(__file__).resolve().parents[2]
try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:
    pass

BASE_MODEL = os.getenv("PRGUARD_BASE_MODEL", str(ROOT / "models" / "base" / "Qwen3-1.7B"))
ADAPTER = os.getenv("PRGUARD_ADAPTER", str(ROOT / "outputs" / "adapters" / "by-role-selected"))
FALLBACK_ADAPTER = os.getenv(
    "PRGUARD_FALLBACK_ADAPTER", str(ROOT / "outputs" / "adapters" / "by-role")
)
OUTPUT_MODE = os.getenv("PRGUARD_OUTPUT_MODE", "evidence_line_id").strip().lower()
EVIDENCE_AWARE_MODE = OUTPUT_MODE == "evidence_line_id"
LEGACY_ROLE_IDS = tuple(
    role_id.strip()
    for role_id in os.getenv("PRGUARD_LEGACY_ROLE_IDS", "test_reviewer").split(",")
    if role_id.strip()
) if EVIDENCE_AWARE_MODE else ()
GRAPH_CHECKPOINT_DB = os.getenv(
    "PRGUARD_GRAPH_CHECKPOINT_DB",
    str(ROOT / "outputs" / "conversations" / "agent_graph.sqlite3"),
)
DEFAULT_REPO_ROOT = os.getenv("PRGUARD_REPO_ROOT", ".")
ROLE_BY_ID = {role.role_id: role for role in ROLES}


@st.cache_resource(show_spinner=False)
def cached_local_model(
    base_model: str,
    adapter_path: str,
    fallback_adapter_path: str,
    legacy_role_ids: tuple[str, ...],
):
    return load_local_model(
        base_model,
        adapter_path,
        legacy_adapter_root=fallback_adapter_path or None,
        legacy_role_ids=legacy_role_ids,
    )


@st.cache_resource(show_spinner=False)
def cached_conversation_store(db_path: str) -> ConversationStore:
    return ConversationStore(db_path)


@st.cache_resource(show_spinner=False)
def cached_graph_resources(db_path: str):
    saver, connection = create_sqlite_checkpointer(db_path)
    return saver, connection, threading.RLock()


@st.cache_resource(show_spinner=False)
def cached_gemini_judge() -> GeminiJudgeClient | None:
    return GeminiJudgeClient.from_env()


@st.cache_data(show_spinner=False)
def cached_training_examples() -> list[dict[str, Any]]:
    return load_examples("train", limit=2500)


def _conversation_label(row: dict[str, Any]) -> str:
    updated = str(row.get("updated_at", ""))[:16].replace("T", " ")
    count = int(row.get("message_count", 0))
    return f"{row['title']} · {updated} · {count} 条消息"


def _assistant_speech_text(validation: dict[str, Any]) -> str:
    if validation.get("status") != "evidence_quote_match":
        return ""
    parts: list[str] = []
    for finding in validation.get("findings", []):
        comment = finding.get("review_comment") or finding.get("finding") or ""
        impact = finding.get("impact") or ""
        fix = finding.get("suggested_fix") or ""
        parts.extend(str(value).strip() for value in (comment, impact, fix) if str(value).strip())
    return "。".join(parts)


def _show_assistant_message(message: dict[str, Any]) -> None:
    role = ROLE_BY_ID.get(message.get("speaker_id"))
    validation = message.get("validation") or {}
    metadata = message.get("metadata") or {}
    if role:
        st.markdown(f"**{role.name}**")

    reflexion_status = metadata.get("reflexion_status")
    if reflexion_status == "candidate_saved":
        st.caption("已保存一条 Reflexion 候选经验；它只是重复出现的历史修正模式，不是事实或当前 diff 证据。")
    elif reflexion_status == "duplicate_observation":
        st.caption("该类 Reflexion 候选已记录过本任务；未重复计数。")
    elif reflexion_status == "not_eligible":
        st.caption("本轮没有通过资格条件的 Reflexion 候选经验。")
    reflexion_keys = metadata.get("reflexion_memory_keys") or []
    if reflexion_keys:
        st.caption(
            "本轮收到以下未验证历史经验提示（已重新按当前 diff 和证据门禁校验）："
            + "、".join(str(key) for key in reflexion_keys)
        )

    quality_status = metadata.get("quality_status")
    correction_count = int(metadata.get("correction_count", 0) or 0)
    if quality_status:
        if quality_status == "accepted_by_gemini_judge":
            judge_result = metadata.get("judge_result") or {}
            decision = judge_result.get("decision") or {}
            confidence = decision.get("confidence")
            confidence_text = f" · Judge置信度 {float(confidence):.2f}" if isinstance(confidence, (int, float)) else ""
            cache_text = " · 命中缓存" if judge_result.get("cache_hit") else ""
            st.caption(
                f"Gemini Judge 已通过 · 修订 {correction_count}/5{confidence_text}{cache_text}；"
                "这是模型评估信号，不等同于语义真值。"
            )
        elif quality_status == "judge_unavailable":
            st.warning("Google Gemini Judge 未能完成。本条保留为未验证候选，没有回退到本地模型自评。")
        elif quality_status == "accepted_by_self_critique":
            st.caption(f"历史记录：本地自检通过 · 修订 {correction_count}/5；不代表语义结论已被证明。")
        elif quality_status == "correction_limit_reached":
            st.warning(f"达到最多 5 轮修订上限，当前草稿仍未通过质量检查（已尝试 {correction_count} 轮）。")
        elif quality_status in {"abstained_by_judge", "abstained_without_finding"}:
            st.caption("当前变更不足以支持可靠结论，角色选择弃答。")
        elif quality_status == "abstained_after_quality_review":
            st.caption("历史记录：质量复核后选择弃答。")

    if validation.get("status") == "evidence_quote_match":
        st.caption(
            "证据 ID 已映射到输入 diff 的变更行。门禁只核验结构和引用，评论语义仍需结合上下文阅读。"
            if validation.get("check_scope") == "role_json_and_exact_changed_line_id"
            else "旧 exact-quote 门禁已核对 diff 原文引用；这不等于判断语义正确。"
        )
        for finding in validation.get("findings", []):
            comment = finding.get("review_comment") or finding.get("finding") or ""
            if comment:
                st.markdown(comment)
            if finding.get("impact"):
                st.write(f"影响：{finding['impact']}")
            if finding.get("suggested_fix"):
                st.write(f"建议：{finding['suggested_fix']}")
            evidence = finding.get("evidence", {})
            if evidence:
                location = ":".join(
                    str(value)
                    for value in (evidence.get("file_path", ""), evidence.get("line_number", ""))
                    if value != ""
                )
                st.caption(
                    f"证据 {finding.get('evidence_id', '')} · {location} · {evidence.get('side', '')}"
                )
                st.code(evidence.get("snippet") or evidence.get("evidence") or "")
        if not validation.get("findings"):
            st.info(validation.get("abstain_reason") or "当前角色没有报告有证据支持的问题。")
    elif validation.get("status") == "abstained":
        st.info(validation.get("abstain_reason") or "当前 diff 没有可引用的变更行，角色选择暂不提出问题。")
    else:
        reasons = ", ".join(validation.get("reasons", ["validation_not_run"]))
        st.warning(f"该草稿没有通过输出校验：{reasons}。请只作为未验证文本阅读。")
        with st.expander("查看原始草稿"):
            st.text(message.get("content", ""))

    sources = metadata.get("guidance_sources") or []
    if sources:
        st.caption("知识片段：" + "；".join(sources))
    tool_trace = metadata.get("tool_trace") or []
    if tool_trace:
        with st.expander("查看本轮只读 MCP 工具调用"):
            for item in tool_trace:
                transport = item.get("transport", "")
                route = "MCP" if transport == "mcp" else "本地只读回退" if transport == "local_fallback" else "工具"
                status = "成功" if item.get("ok") else "受限/失败"
                target = item.get("path") or ""
                detail = f" · {target}" if target else ""
                st.caption(f"{route} / {item.get('name', 'tool')}：{status}{detail}")
                if item.get("error"):
                    st.caption(f"原因：{item['error']}")
    agent_trace = metadata.get("agent_trace") or []
    if agent_trace:
        with st.expander("查看 LangGraph 执行轨迹"):
            for item in agent_trace:
                role_label = f" · {item['role_id']}" if item.get("role_id") else ""
                reason = f" · {item['reason']}" if item.get("reason") else ""
                st.caption(
                    f"{item.get('node', 'node')}{role_label}：{item.get('status', 'completed')}{reason}"
                )
    quality_trace = metadata.get("quality_trace") or []
    if quality_trace:
        with st.expander("查看本角色的 ReAct 质量控制轮次"):
            for item in quality_trace:
                round_no = item.get("round", 0)
                action = item.get("decision", "unknown")
                gate = item.get("gate_status", "unknown")
                tool_name = item.get("tool_name")
                tool_text = f" · 工具：{tool_name}" if tool_name else ""
                codes = "、".join(item.get("issue_codes") or [])
                code_text = f" · 检查项：{codes}" if codes else ""
                scores = item.get("judge_scores") or {}
                score_text = f" · Judge分项 {scores}" if scores else ""
                model_text = f" · 模型 {item['judge_model']}" if item.get("judge_model") else ""
                latency = item.get("judge_latency_ms")
                latency_text = f" · {float(latency):.0f} ms" if isinstance(latency, (int, float)) else ""
                usage = item.get("judge_usage") or {}
                token_count = usage.get("total_tokens")
                token_text = f" · {int(token_count)} tokens" if isinstance(token_count, (int, float)) else ""
                st.caption(
                    f"第 {round_no} 轮检查：{action} · 证据门禁 {gate}"
                    f"{model_text}{latency_text}{token_text}{score_text}{tool_text}{code_text}"
                )
    revision_history = metadata.get("revision_history") or []
    if revision_history:
        with st.expander("查看本角色修订前保留的候选版本"):
            for item in revision_history:
                st.markdown(f"**第 {item.get('attempt', '?')} 次候选**")
                st.text(item.get("response", ""))
                st.caption(
                    "证据门禁："
                    + str((item.get("validation") or {}).get("status", "unknown"))
                    + "；该版本保留作审计，未被覆盖。"
                )
                prior_judge = item.get("judge") or {}
                if prior_judge:
                    st.json(prior_judge.get("decision", prior_judge))
    memory_ids = metadata.get("project_memory_ids") or []
    if memory_ids:
        st.caption(f"参考了 {len(memory_ids)} 条本仓库长期记忆（历史上下文，不作为 diff 证据）。")
    if role:
        speech = _assistant_speech_text(validation)
        if speech:
            components.html(role_voice_card_html(role, speech), height=102, scrolling=False)


def _render_history(messages: list[dict[str, Any]]) -> None:
    for message in messages:
        if message["speaker_type"] == "user":
            with st.chat_message("user"):
                st.markdown(message["content"])
        elif message["speaker_type"] == "assistant":
            with st.chat_message("assistant"):
                _show_assistant_message(message)


def _chat_reply_text(message: dict[str, Any]) -> str:
    validation = message.get("validation") or {}
    status = validation.get("status")
    if status == "abstained":
        return str(validation.get("abstain_reason") or "本轮变更没有足够证据支持该角色提出问题。")
    if status != "evidence_quote_match":
        return ""
    findings = validation.get("findings") or []
    comments: list[str] = []
    for finding in findings:
        comment = str(finding.get("review_comment") or finding.get("finding") or "").strip()
        if comment:
            comments.append(comment)
        impact = str(finding.get("impact") or "").strip()
        fix = str(finding.get("suggested_fix") or "").strip()
        if impact:
            comments.append(f"影响：{impact}")
        if fix:
            comments.append(f"建议：{fix}")
    return "\n\n".join(comments)


def _render_chat_history(messages: list[dict[str, Any]]) -> None:
    """Render only user/role conversation content; diagnostics live elsewhere."""
    for message in messages:
        speaker_type = message.get("speaker_type")
        if speaker_type == "user":
            with st.chat_message("user"):
                st.markdown(str(message.get("content") or ""))
            continue
        if speaker_type != "assistant":
            continue
        reply = _chat_reply_text(message)
        if not reply:
            # Unverified drafts and failures are shown on the diagnostics page.
            continue
        role = ROLE_BY_ID.get(message.get("speaker_id"))
        label = role.name if role else "Reviewer"
        with st.chat_message("assistant"):
            st.markdown(f"**{label}**")
            st.markdown(reply)


def _sanitize_diagnostic_error(exc: Exception) -> tuple[str, str]:
    message = str(exc)[:1000]
    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        secret = os.getenv(env_name, "").strip()
        if secret:
            message = message.replace(secret, "[redacted-key]")
    message = re.sub(r"(?i)\b(?:AQ|AIza)[A-Za-z0-9._-]{12,}", "[redacted-key]", message)
    message = re.sub(r"(?i)(api[_ -]?key\s*[:=]\s*)[^\s,;]+", r"\1[redacted]", message)
    return type(exc).__name__, message


def run_app() -> None:
    st.set_page_config(page_title="PRGuard 多角色对话", page_icon="🛡️", layout="wide")
    view = st.sidebar.radio(
        "界面",
        options=["聊天", "诊断与角色"],
        horizontal=True,
        key="prguard_view",
    )
    st.title("PRGuard" if view == "聊天" else "诊断与角色")

    db_path = os.getenv("PRGUARD_MEMORY_DB", str(DEFAULT_DB_PATH))
    store = cached_conversation_store(db_path)
    graph_saver, _graph_connection, graph_lock = cached_graph_resources(GRAPH_CHECKPOINT_DB)
    judge_client = cached_gemini_judge()
    if view == "诊断与角色" and judge_client:
        st.info(
            "Gemini Judge 会把本轮 Issue、diff、候选回复及必要的仓库上下文发送到 Google。"
            "若密钥仍在免费层级，Google 说明提示与回复可能用于改进产品；仅评审公开或已获准外发的数据。"
        )
    elif view == "诊断与角色":
        st.warning(
            "Gemini Judge 未配置或已关闭。评审草稿仍会保留，但标记为未验证；"
            "系统不会回退到本地模型自评。"
        )
    conversations = store.list_conversations()
    ids = [row["id"] for row in conversations]
    active_id = st.session_state.get("active_chat_id")
    if active_id not in ids:
        active_id = None
        st.session_state["active_chat_id"] = None

    role_names = {role.role_id: role.name for role in ROLES}
    selected_index = ids.index(active_id) + 1 if active_id in ids else 0

    with st.sidebar:
        st.header("新建对话")
        draft_title = st.text_input("对话标题（可选）", key="draft_title")
        draft_issue = st.text_area(
            "Issue / 验收要求",
            height=100,
            placeholder="描述本次变更要解决的问题和验收条件……",
            key="draft_issue",
        )
        draft_diff = st.text_area(
            "Pull Request diff",
            height=190,
            placeholder="粘贴 git diff 或关键变更片段……",
            key="draft_diff",
        )
        stored_conversation = store.get_conversation(active_id) if active_id else None
        configured_repo_root = (
            stored_conversation.get("repo_root")
            if stored_conversation and stored_conversation.get("repo_root")
            else os.getenv("PRGUARD_REPO_ROOT", ".")
        )
        try:
            repo_root_default = str(resolve_allowed_repo_root(configured_repo_root))
        except ValueError:
            repo_root_default = str(resolve_allowed_repo_root(None))
        repo_root_key = f"repo_root_{active_id or 'new'}"
        draft_repo_root = st.text_input(
            "本地仓库根目录（MCP 只读范围）",
            value=repo_root_default,
            key=repo_root_key,
            help="工具只读取 .env 中 PRGUARD_ALLOWED_REPO_ROOTS 授权的目录；不会执行 shell 或写文件。",
        )
        stored_tone = (
            stored_conversation.get("tone_mode", "中性专业")
            if stored_conversation
            else "中性专业"
        )
        tone_key = f"tone_{active_id or 'new'}"
        if tone_key not in st.session_state:
            st.session_state[tone_key] = stored_tone
        tone_mode = st.selectbox(
            "表达语气",
            options=list(TONE_MODES),
            index=list(TONE_MODES).index(st.session_state[tone_key]),
            key=tone_key,
        )
        if st.button("以此背景开启新对话", type="primary", use_container_width=True):
            if not draft_diff.strip():
                st.warning("请先填写 PR diff。")
            else:
                try:
                    selected_repo_root = str(resolve_allowed_repo_root(draft_repo_root))
                except ValueError as exc:
                    st.error(f"仓库目录未授权：{exc}")
                else:
                    new_id = store.create_conversation(
                        draft_issue,
                        draft_diff,
                        title=draft_title.strip() or None,
                        tone_mode=tone_mode,
                        repo_root=selected_repo_root,
                    )
                    st.session_state["active_chat_id"] = new_id
                    st.rerun()

        st.divider()
        st.header("历史对话")
        conversations = store.list_conversations()
        id_to_row = {row["id"]: row for row in conversations}
        choice = st.selectbox(
            "选择要继续的对话",
            options=[None, *id_to_row],
            index=selected_index if selected_index <= len(id_to_row) else 0,
            format_func=lambda value: "新建对话" if value is None else _conversation_label(id_to_row[value]),
        )
        if choice != st.session_state.get("active_chat_id"):
            st.session_state["active_chat_id"] = choice
            st.rerun()
        if choice and st.button("删除当前对话", use_container_width=True):
            with graph_lock:
                graph_saver.delete_thread(choice)
                store.delete_conversation(choice)
            st.session_state["active_chat_id"] = None
            st.rerun()

        memory_scope_raw = (
            stored_conversation.get("repo_root")
            if stored_conversation and stored_conversation.get("repo_root")
            else draft_repo_root
        )
        try:
            memory_scope = str(resolve_allowed_repo_root(memory_scope_raw))
        except ValueError:
            memory_scope = ""
        with st.expander("仓库长期记忆", expanded=False):
            if not memory_scope:
                st.warning("当前仓库路径不在允许范围内，暂不可读取或保存项目记忆。")
            else:
                st.caption(f"记忆范围：{Path(memory_scope).name}。只有你手动保存的内容会进入这里；不要保存密钥或私人信息。")
                with st.form("project_memory_form"):
                    memory_type = st.selectbox(
                        "记忆类型",
                        options=["repository_convention", "accepted_decision", "technical_fact"],
                        format_func=lambda value: {
                            "repository_convention": "仓库约定",
                            "accepted_decision": "已确认决策",
                            "technical_fact": "技术事实",
                        }[value],
                    )
                    memory_content = st.text_area(
                        "保存一条已确认的仓库记忆",
                        max_chars=1200,
                        placeholder="例如：该模块的公共 API 兼容性需要保持……",
                    )
                    save_memory = st.form_submit_button("保存到本仓库")
                if save_memory:
                    try:
                        store.add_project_memory(
                            memory_scope,
                            memory_type,
                            memory_content,
                            source_conversation_id=active_id,
                        )
                        st.success("已保存为本仓库长期记忆。")
                        st.rerun()
                    except ValueError as exc:
                        st.warning(str(exc))
                for memory in store.list_project_memories(memory_scope, limit=20):
                    st.markdown(
                        f"**{memory['memory_type']}** · {memory['created_at'][:10]}"
                    )
                    st.write(memory["content"])
                    if st.button("删除这条记忆", key=f"delete_project_memory_{memory['memory_id']}"):
                        store.delete_project_memory(memory_scope, int(memory["memory_id"]))
                        st.rerun()

        with st.expander("跨会话 Reflexion 候选经验", expanded=False):
            reflexion_enabled = st.checkbox(
                "启用本仓库 Reflexion 经验收集",
                value=False,
                key="prguard_reflexion_enabled",
                help="仅记录 Gemini 高置信通过且发生过修订的结构化通用 lesson code；不保存 diff、Issue 或评审原文。",
            )
            st.caption(
                "经验以候选形式保存，不是仓库事实；只有同一角色、同一仓库中跨至少两个不同任务重复出现，"
                "且历史 Judge 置信度均达到门槛时才会被检索。当前 diff 与证据门禁优先。"
            )
            if memory_scope:
                reflexion_rows = store.list_reflexion_candidates(memory_scope, limit=100)
                if not reflexion_rows:
                    st.caption("本仓库还没有 Reflexion 候选经验。")
                for item in reflexion_rows:
                    role_label = role_names.get(item["role_id"], item["role_id"])
                    lesson = REFLEXION_LESSONS.get(item["lesson_key"], "Unknown lesson code.")
                    st.markdown(f"**{role_label} · {item['lesson_key']}**")
                    st.write(lesson)
                    st.caption(
                        f"独立任务数：{item['independent_tasks']}；历史最高 Judge 置信度："
                        f"{float(item['max_judge_confidence']):.2f}；最近记录：{str(item['last_seen_at'])[:10]}；"
                        f"过期时间：{str(item['earliest_expiry'])[:10]}。这是候选经验，不是正确性证明。"
                    )
                    if st.button(
                        "删除这条候选经验",
                        key=f"delete_reflexion_{item['role_id']}_{item['lesson_key']}",
                    ):
                        store.delete_reflexion_candidate(
                            memory_scope, item["role_id"], item["lesson_key"]
                        )
                        st.rerun()
                if reflexion_rows:
                    confirm_clear_reflexion = st.checkbox(
                        "确认清空当前仓库的所有 Reflexion 候选",
                        key="confirm_clear_reflexion",
                    )
                    if st.button(
                        "清空本仓库 Reflexion 候选",
                        disabled=not confirm_clear_reflexion,
                        key="clear_reflexion_candidates",
                    ):
                        store.clear_reflexion_candidates(memory_scope)
                        st.rerun()
            else:
                st.warning("当前仓库路径不在允许范围内，Reflexion 经验存储不可用。")

        if EVIDENCE_AWARE_MODE and LEGACY_ROLE_IDS:
            fallback_names = "、".join(
                ROLE_BY_ID[role_id].name
                for role_id in LEGACY_ROLE_IDS
                if role_id in ROLE_BY_ID
            )
            st.info(f"{fallback_names or '指定角色'}使用旧 Adapter；其他角色使用证据感知 Adapter。")
        else:
            st.caption("输出协议：" + ("diff 行 ID 证据" if EVIDENCE_AWARE_MODE else "旧 findings exact-quote"))
        st.caption("模型和对话历史保存在本机；PRGuard 不会将 PR 评论写回 GitHub。")

    active_id = st.session_state.get("active_chat_id")
    conversation = store.get_conversation(active_id) if active_id else None
    messages = store.get_messages(active_id) if active_id else []

    if view == "诊断与角色":
        st.subheader("路由、评审诊断与失败记录")
        if conversation:
            st.caption(f"当前会话：{conversation['title']}")
            with st.expander("PR 背景", expanded=False):
                st.markdown(conversation["issue"] or "未填写 Issue")
                st.code(conversation["diff"], language="diff")
            for message in messages:
                if message.get("speaker_type") == "user":
                    with st.chat_message("user"):
                        st.markdown(str(message.get("content") or ""))
                    continue
                if message.get("speaker_type") == "system":
                    with st.expander("本轮失败或系统诊断", expanded=True):
                        st.error(str(message.get("content") or "未记录错误详情"))
                    continue
                if message.get("speaker_type") != "assistant":
                    continue
                metadata = message.get("metadata") or {}
                route = metadata.get("router_decision") or {}
                if route:
                    route_names = [ROLE_BY_ID[r].name for r in route.get("selected_role_ids", []) if r in ROLE_BY_ID]
                    st.caption(
                        "主 Router 路由："
                        + ("、".join(route_names) or "未选出角色")
                        + f"；模式：{route.get('route_mode', 'unknown')}；理由：{route.get('reason', '')}"
                    )
                _show_assistant_message(message)
        else:
            st.info("请先在左侧创建或选择一个 PR 会话。")
        st.subheader("五个角色的人设")
        for role in ROLES:
            with st.expander(role.name):
                st.write(f"性格：{role.personality}")
                st.write(f"知识背景：{role.professional_background}")
                st.write(f"经历原型：{role.experience_story}")
                st.caption(f"说话方式：{role.speaking_style}")
        return

    if conversation:
        if tone_mode != conversation["tone_mode"]:
            store.update_tone(active_id, tone_mode)
            conversation["tone_mode"] = tone_mode
    else:
        st.info("先在左侧填写 Issue 和 diff 并开启对话。")

    _render_chat_history(messages)

    user_message = st.chat_input(
        "输入问题或继续追问……",
        disabled=not conversation,
    )
    if user_message and conversation:
        store.update_tone(active_id, tone_mode)
        store.append_message(
            active_id,
            speaker_type="user",
            speaker_id="user",
            content=user_message,
        )
        history = store.get_messages(active_id)[:-1]
        training_examples = cached_training_examples()
        try:
            with st.spinner("主 Router 正在判断本轮需要哪些评审角色……"):
                tokenizer, model = cached_local_model(
                    BASE_MODEL,
                    ADAPTER,
                    FALLBACK_ADAPTER if LEGACY_ROLE_IDS else "",
                    LEGACY_ROLE_IDS,
                )

                def generate(**kwargs: Any) -> str:
                    return generate_review(
                        tokenizer,
                        model,
                        system_prompt=kwargs["system_prompt"],
                        user_prompt=kwargs["user_prompt"],
                        adapter_name=kwargs.get("adapter_name"),
                        max_new_tokens=kwargs.get("max_new_tokens", 180),
                        deterministic=EVIDENCE_AWARE_MODE,
                    )

                agent = ReviewAgentGraph(
                    generate=generate,
                    training_examples=training_examples,
                    conversation_store=store,
                    checkpointer=graph_saver,
                    judge_client=judge_client,
                    execution_lock=graph_lock,
                )
                graph_state = agent.invoke(
                    {
                        "conversation_id": active_id,
                        "issue": conversation["issue"],
                        "diff": conversation["diff"],
                        "current_message": user_message,
                        "conversation_history": history,
                        "auto_route": True,
                        "evidence_aware": EVIDENCE_AWARE_MODE,
                        "legacy_role_ids": list(LEGACY_ROLE_IDS),
                        "tone_mode": tone_mode,
                        "repo_root": conversation.get("repo_root") or DEFAULT_REPO_ROOT,
                        "reflexion_enabled": bool(st.session_state.get("prguard_reflexion_enabled", False)),
                    }
                )
                results = graph_state.get("results", [])
                agent_trace = graph_state.get("agent_trace", [])
                for result in results:
                    store.append_message(
                        active_id,
                        speaker_type="assistant",
                        speaker_id=result["role_id"],
                        content=result["response"],
                        validation=result["validation"],
                        metadata={
                            "guidance_sources": result["guidance_sources"],
                            "example_sources": result["example_sources"],
                            "tone_mode": tone_mode,
                            "tool_trace": result.get("tool_trace", []),
                            "project_memory_ids": result.get("project_memory_ids", []),
                            "agent_trace": agent_trace,
                            "router_decision": result.get("router_decision", graph_state.get("router_decision", {})),
                            "quality_status": result.get("quality_status", ""),
                            "correction_count": result.get("correction_count", 0),
                            "quality_trace": result.get("quality_trace", []),
                            "judge_result": result.get("judge_result", {}),
                            "revision_history": result.get("revision_history", []),
                            "reflexion_status": result.get("reflexion_status", "disabled"),
                            "reflexion_candidate_ids": result.get("reflexion_candidate_ids", []),
                            "reflexion_memory_keys": result.get("reflexion_memory_keys", []),
                        },
                    )
            st.rerun()
        except Exception as exc:
            error_type, error_message = _sanitize_diagnostic_error(exc)
            try:
                store.append_message(
                    active_id,
                    speaker_type="system",
                    speaker_id="diagnostics",
                    content=f"{error_type}: {error_message}",
                    metadata={"diagnostic_type": error_type},
                )
            except Exception:
                st.session_state.setdefault("prguard_diagnostic_errors", []).append(
                    {"conversation_id": active_id, "error_type": error_type, "message": error_message}
                )
            st.rerun()
