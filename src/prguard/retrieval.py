from __future__ import annotations

import re
import os
from math import log
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

from .data import PROJECT_ROOT, load_examples
from .roles import ReviewRole


TOKEN_RE = re.compile(r"[a-z0-9_./-]+|[\u4e00-\u9fff]+", re.IGNORECASE)
BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60.0
DENSE_MAX_LENGTH = 384
DENSE_BATCH_SIZE = 16
RANKERS = {"overlap", "bm25", "dense", "hybrid"}


def tokenize(text: str) -> list[str]:
    terms: list[str] = []
    for part in TOKEN_RE.findall(text.lower()):
        if part and "\u4e00" <= part[0] <= "\u9fff":
            if len(part) <= 2:
                terms.append(part)
            else:
                terms.extend(part[i : i + 2] for i in range(len(part) - 1))
        else:
            terms.append(part)
    return terms


def _markdown_chunks(text: str) -> list[tuple[str, str]]:
    chunks: list[tuple[str, str]] = []
    title = "角色通用知识"
    lines: list[str] = []
    for line in text.splitlines():
        if line.startswith("#"):
            if lines:
                content = "\n".join(lines).strip()
                if content:
                    chunks.append((title, content))
            title = line.lstrip("# ").strip() or "角色通用知识"
            lines = [line]
        else:
            lines.append(line)
    if lines:
        content = "\n".join(lines).strip()
        if content:
            chunks.append((title, content))
    return chunks


def _bm25_scores(query: str, documents: list[str]) -> list[float]:
    """Small deterministic BM25 ranker over the project's tokenization."""
    query_terms = set(tokenize(query))
    if not query_terms or not documents:
        return [0.0] * len(documents)
    term_frequencies, lengths, average_length, document_frequency = _bm25_corpus_index(
        tuple(documents)
    )
    scores: list[float] = []
    total_documents = len(documents)
    for frequencies, length in zip(term_frequencies, lengths):
        score = 0.0
        normalization = BM25_K1 * (1.0 - BM25_B + BM25_B * length / max(average_length, 1.0))
        for term in query_terms:
            term_frequency = frequencies.get(term, 0)
            if term_frequency == 0:
                continue
            doc_frequency = document_frequency.get(term, 0)
            inverse_document_frequency = log(1.0 + (total_documents - doc_frequency + 0.5) / (doc_frequency + 0.5))
            score += inverse_document_frequency * term_frequency * (BM25_K1 + 1.0) / (term_frequency + normalization)
        scores.append(score)
    return scores


@lru_cache(maxsize=8)
def _bm25_corpus_index(
    documents: tuple[str, ...],
) -> tuple[tuple[Counter[str], ...], tuple[int, ...], float, Counter[str]]:
    """Cache per-role corpus statistics so repeated questions only tokenize the query."""
    tokenized = [tokenize(document) for document in documents]
    lengths = tuple(len(tokens) for tokens in tokenized)
    term_frequencies = tuple(Counter(tokens) for tokens in tokenized)
    document_frequency: Counter[str] = Counter()
    for frequencies in term_frequencies:
        document_frequency.update(frequencies.keys())
    average_length = sum(lengths) / max(len(lengths), 1)
    return term_frequencies, lengths, average_length, document_frequency


def _overlap_scores(query: str, documents: list[str]) -> list[float]:
    query_terms = set(tokenize(query))
    return [float(len(query_terms & set(tokenize(document)))) for document in documents]


def _resolve_embedding_model_path(embedding_model_path: str | Path | None) -> str:
    configured = embedding_model_path or os.getenv("PRGUARD_EMBEDDING_MODEL", "").strip()
    if not configured:
        raise ValueError(
            "Dense/hybrid retrieval requires a local embedding model path. "
            "Set PRGUARD_EMBEDDING_MODEL or pass embedding_model_path; no model is downloaded automatically."
        )
    path = Path(configured).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Local embedding model directory does not exist: {path}")
    return str(path)


def _embedding_device() -> str:
    # Default to CPU so a retrieval model does not compete with the Qwen review model's GPU memory.
    device = os.getenv("PRGUARD_EMBEDDING_DEVICE", "cpu").strip().casefold() or "cpu"
    if device not in {"cpu", "cuda"}:
        raise ValueError("PRGUARD_EMBEDDING_DEVICE must be 'cpu' or 'cuda'.")
    return device


@lru_cache(maxsize=2)
def _load_local_encoder(model_path: str, device: str):
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Dense retrieval requires the project's torch and transformers packages.") from exc

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
        model = AutoModel.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
        model.to(device)
        model.eval()
    except Exception as exc:
        raise RuntimeError(
            "Could not load the local embedding model. Check that it is a compatible local Transformers encoder; "
            "network downloads and remote model code are disabled."
        ) from exc
    return torch, tokenizer, model, device


def _encode_local_texts(texts: list[str], model_path: str, device: str) -> Any:
    torch, tokenizer, model, device = _load_local_encoder(model_path, device)
    if not texts:
        return torch.empty((0, 0), dtype=torch.float32)
    batches = []
    with torch.inference_mode():
        for start in range(0, len(texts), DENSE_BATCH_SIZE):
            encoded = tokenizer(
                texts[start : start + DENSE_BATCH_SIZE],
                padding=True,
                truncation=True,
                max_length=DENSE_MAX_LENGTH,
                return_tensors="pt",
            )
            encoded = {name: value.to(device) for name, value in encoded.items()}
            hidden = model(**encoded).last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            batches.append(torch.nn.functional.normalize(pooled.float(), p=2, dim=1).cpu())
    return torch.cat(batches, dim=0)


@lru_cache(maxsize=1)
def _cached_document_vectors(model_path: str, device: str, documents: tuple[str, ...]) -> Any:
    """Cache one local corpus embedding matrix; the key includes all text for safe invalidation."""
    return _encode_local_texts(list(documents), model_path, device)


def _dense_scores(
    query: str,
    documents: list[str],
    embedding_model_path: str | Path | None = None,
) -> list[float]:
    if not documents:
        return []
    if not query.strip():
        return [0.0] * len(documents)
    model_path = _resolve_embedding_model_path(embedding_model_path)
    device = _embedding_device()
    doc_vectors = _cached_document_vectors(model_path, device, tuple(documents))
    query_vector = _encode_local_texts([query], model_path, device)[0]
    similarities = doc_vectors @ query_vector
    return [float(value) for value in similarities.tolist()]


def _ranked_indices(scores: list[float]) -> list[int]:
    return sorted(range(len(scores)), key=lambda index: (-scores[index], index))


def _retrieval_scores(
    query: str,
    documents: list[str],
    ranker: str,
    embedding_model_path: str | Path | None = None,
) -> list[float]:
    if not query.strip():
        return [0.0] * len(documents)
    if ranker == "overlap":
        return _overlap_scores(query, documents)
    if ranker == "bm25":
        return _bm25_scores(query, documents)
    if ranker == "dense":
        return _dense_scores(query, documents, embedding_model_path)
    if ranker == "hybrid":
        sparse_order = _ranked_indices(_bm25_scores(query, documents))
        dense_order = _ranked_indices(_dense_scores(query, documents, embedding_model_path))
        sparse_ranks = {index: rank for rank, index in enumerate(sparse_order, 1)}
        dense_ranks = {index: rank for rank, index in enumerate(dense_order, 1)}
        return [
            0.5 / (RRF_K + sparse_ranks[index]) + 0.5 / (RRF_K + dense_ranks[index])
            for index in range(len(documents))
        ]
    raise ValueError(f"ranker must be one of: {', '.join(sorted(RANKERS))}")


def _resolve_ranker(ranker: str | None) -> str:
    selected = (ranker or os.getenv("PRGUARD_RETRIEVAL_RANKER", "bm25")).strip().casefold()
    if selected not in RANKERS:
        raise ValueError(f"ranker must be one of: {', '.join(sorted(RANKERS))}")
    return selected


def retrieve_guidance(
    role: ReviewRole,
    query: str,
    top_k: int = 3,
    *,
    ranker: str | None = None,
    embedding_model_path: str | Path | None = None,
) -> list[dict[str, str]]:
    ranker = _resolve_ranker(ranker)
    path = PROJECT_ROOT / "data" / "knowledge" / f"{role.role_id}.md"
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    chunks = [
        (title, content)
        for title, content in _markdown_chunks(text)
        if not any(marker in title.casefold() for marker in ("案例", "case", "经历案例"))
    ]
    if not chunks:
        return []

    documents = [content for _, content in chunks]
    scores = _retrieval_scores(query, documents, ranker, embedding_model_path)
    scored = [
        (scores[index], index, title, content)
        for index, (title, content) in enumerate(chunks)
    ]
    matched = [item for item in scored if item[0] > 0]
    if ranker in {"dense", "hybrid"} and query.strip():
        matched = scored
    if matched:
        selected = sorted(matched, key=lambda item: (-item[0], item[1]))[:top_k]
    else:
        preferred = [
            item for item in scored
            if any(term in item[2].casefold() for term in ("专业知识", "职责范围", "角色人设"))
        ]
        selected = preferred[:top_k] or scored[:top_k]

    relative_path = str(path.relative_to(PROJECT_ROOT))
    return [
        {
            "source": f"{relative_path}#{title}",
            "content": content[:3000],
        }
        for _, _, title, content in selected
    ]


def retrieve_similar_comments(
    role: ReviewRole,
    query: str,
    *,
    top_k: int = 3,
    rows: list[dict[str, Any]] | None = None,
    ranker: str | None = None,
    embedding_model_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    if top_k <= 0:
        return []
    ranker = _resolve_ranker(ranker)
    examples = rows if rows is not None else load_examples("train", limit=5000)
    candidates = [row for row in examples if row.get("role_id") == role.role_id]
    raw_candidates: list[tuple[int, str, str, dict[str, Any]]] = []
    for index, row in enumerate(candidates):
        user_text = row.get("messages", [{}, {}, {}])[1].get("content", "")
        comment = row.get("source", {}).get("review_comment") or row.get("messages", [{}, {}, {}])[2].get("content", "")
        raw_candidates.append((index, user_text, comment, row))
    documents = [item[1] for item in raw_candidates]
    scores = _retrieval_scores(query, documents, ranker, embedding_model_path)
    scored: list[tuple[float, int, dict[str, Any]]] = []
    for score, (index, _user_text, comment, row) in zip(scores, raw_candidates):
        if score > 0 or (ranker in {"dense", "hybrid"} and query.strip()):
            scored.append((score, index, {"comment": comment, **row.get("source", {}), "retrieval_score": score}))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [item[2] for item in scored[:top_k]]

