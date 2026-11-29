"""Lightweight candidate-task retrieval for the team workspace."""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import asdict, dataclass
from typing import Any, Protocol


def normalize_text(text: str) -> str:
    normalized = str(text or "").casefold()
    return re.sub(r"[^\w\u4e00-\u9fff]+", "", normalized).replace("_", "")


def text_units(text: str) -> set[str]:
    compact = normalize_text(text)
    units: set[str] = set()
    if not compact:
        return units
    units.update(compact)
    if len(compact) > 1:
        units.update(
            compact[index : index + 2]
            for index in range(len(compact) - 1)
        )
    if len(compact) > 2:
        units.update(
            compact[index : index + 3]
            for index in range(len(compact) - 2)
        )
    return units


def stable_text_hash(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def cosine(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    return numerator / (left_norm * right_norm)


class EmbeddingProvider(Protocol):
    name: str

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        ...


class HashingEmbeddingProvider:
    """Dependency-free deterministic fallback for offline and test environments."""

    name = "hashing-char-v1"

    def __init__(self, dimensions: int = 384):
        self.dimensions = dimensions

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for unit in text_units(text):
            digest = hashlib.blake2b(
                unit.encode("utf-8"),
                digest_size=8,
            ).digest()
            raw = int.from_bytes(digest, "little")
            index = raw % self.dimensions
            sign = 1.0 if (raw >> 8) & 1 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        if not norm:
            return vector
        return [value / norm for value in vector]


class SentenceTransformerEmbeddingProvider:
    """Optional local embedding model; never downloads a model implicitly."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.name = f"sentence-transformers:{model_name}"
        self._model = None

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "未安装 sentence-transformers，无法启用语义向量模型。"
                ) from exc
            self._model = SentenceTransformer(
                self.model_name,
                local_files_only=True,
            )
        vectors = self._model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [
            [float(value) for value in vector]
            for vector in vectors
        ]


def build_embedding_provider(
    model_name: str | None,
) -> EmbeddingProvider:
    clean = str(model_name or "").strip()
    if not clean or clean.casefold() in {
        "hashing",
        "offline",
        "char",
    }:
        return HashingEmbeddingProvider()
    return SentenceTransformerEmbeddingProvider(clean)


@dataclass(frozen=True, slots=True)
class Candidate:
    task_id: str
    title: str
    score: float
    lexical_score: float
    embedding_score: float
    objective_score: float
    keyword_hits: tuple[str, ...]
    reason: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _overlap(left: str, right: str) -> float:
    left_units = text_units(left)
    right_units = text_units(right)
    if not left_units or not right_units:
        return 0.0
    return len(left_units & right_units) / math.sqrt(
        len(left_units) * len(right_units)
    )


def task_text(task: dict[str, Any]) -> str:
    return " ".join(
        [
            str(task.get("title") or ""),
            str(task.get("definition_of_done") or ""),
            str(task.get("next_action") or ""),
            " ".join(
                str(item) for item in task.get("keywords", [])
            ),
        ]
    )


def retrieve_candidates(
    message: str,
    *,
    tasks: list[dict[str, Any]],
    objective: str,
    message_vector: list[float],
    task_vectors: dict[str, list[float]],
    objective_vector: list[float],
    limit: int = 5,
) -> list[Candidate]:
    candidates: list[Candidate] = []
    for task in tasks:
        task_id = str(task["id"])
        keywords = [
            str(item).casefold().strip()
            for item in task.get("keywords", [])
            if str(item).strip()
        ]
        matched = tuple(
            keyword
            for keyword in keywords
            if keyword in message.casefold()
        )
        keyword_score = min(
            1.0,
            len(matched) / max(2, min(5, len(keywords))),
        )
        lexical = _overlap(message, task_text(task))
        lexical_score = 0.72 * lexical + 0.28 * keyword_score
        semantic = max(
            0.0,
            cosine(message_vector, task_vectors.get(task_id, [])),
        )
        objective_score = max(
            0.0,
            cosine(objective_vector, task_vectors.get(task_id, [])),
        )
        score = (
            0.42 * lexical_score
            + 0.38 * semantic
            + 0.12 * objective_score
            + 0.08 * keyword_score
        )
        reason = (
            f"关键词命中 {len(matched)} 个，"
            f"文本重合 {lexical_score:.0%}，"
            f"语义接近 {semantic:.0%}"
        )
        candidates.append(
            Candidate(
                task_id=task_id,
                title=str(task.get("title") or ""),
                score=round(score, 4),
                lexical_score=round(lexical_score, 4),
                embedding_score=round(semantic, 4),
                objective_score=round(objective_score, 4),
                keyword_hits=matched,
                reason=reason,
            )
        )
    return sorted(
        candidates,
        key=lambda item: item.score,
        reverse=True,
    )[: max(1, min(limit, len(candidates)))]

