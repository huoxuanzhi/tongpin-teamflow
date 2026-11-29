"""Structured LLM judge for candidate team tasks."""
from __future__ import annotations

import json
import re
from typing import Any

from .team_alignment import KIND_LABELS, AlignmentDecision
from .team_retrieval import Candidate


class TeamJudgeError(ValueError):
    pass


_SYSTEM_PROMPT = """你是小队任务证据裁判。你只判断给定消息是否改变候选任务状态。
只输出一个 JSON 对象，不要 Markdown，不要解释 JSON 之外的内容。
task_id 必须来自候选任务。不要因为消息活跃就提高进度。
交付、决定、承诺、阻塞、依赖必须区分。
阻塞和依赖的 progress_delta 必须为 0。
progress_delta 是建议增量：delivered <= 0.35，decision <= 0.18，
commitment <= 0.10。所有分数在 0 到 1 之间。"""


def _clean_json(text: str) -> str:
    clean = str(text or "").strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", clean, re.S)
    if fenced:
        return fenced.group(1)
    start = clean.find("{")
    end = clean.rfind("}")
    if start >= 0 and end > start:
        return clean[start : end + 1]
    return clean


def _number(
    payload: dict[str, Any],
    key: str,
    *,
    default: float,
    low: float = 0.0,
    high: float = 1.0,
) -> float:
    try:
        value = float(payload.get(key, default))
    except (TypeError, ValueError) as exc:
        raise TeamJudgeError(f"{key} 不是数字。") from exc
    return max(low, min(high, value))


def judge_with_llm(
    *,
    message: str,
    project: dict[str, Any],
    candidates: list[Candidate],
    completion_client: Any,
) -> tuple[AlignmentDecision, dict[str, Any]]:
    if completion_client is None or not hasattr(completion_client, "complete"):
        raise TeamJudgeError("没有可用的 LLM completion client。")
    candidate_payload = [
        {
            "task_id": item.task_id,
            "title": item.title,
            "retrieval_score": item.score,
            "retrieval_reason": item.reason,
        }
        for item in candidates
    ]
    user_payload = {
        "project": {
            "objective": project.get("objective"),
            "success_criteria": project.get("success_criteria"),
        },
        "message": message,
        "candidate_tasks": candidate_payload,
        "output_schema": {
            "task_id": "candidate task_id",
            "kind": "delivered|decision|commitment|blocker|dependency|discussion",
            "claim": "不超过 120 字的可核对事实",
            "relevance": "0..1",
            "evidence_strength": "0..1",
            "intent_strength": "0..1",
            "goal_fit": "0..1",
            "confidence": "0..1",
            "progress_delta": "0..0.35",
            "reason": "为什么属于该任务以及为什么推进/不推进",
        },
    }
    raw_text = completion_client.complete(
        system=_SYSTEM_PROMPT,
        user=json.dumps(user_payload, ensure_ascii=False),
    )
    try:
        payload = json.loads(_clean_json(raw_text))
    except json.JSONDecodeError as exc:
        raise TeamJudgeError("LLM 没有返回合法 JSON。") from exc
    if not isinstance(payload, dict):
        raise TeamJudgeError("LLM 返回值不是 JSON 对象。")

    allowed_ids = {item.task_id for item in candidates}
    task_id = str(payload.get("task_id") or "")
    if task_id not in allowed_ids:
        raise TeamJudgeError("LLM 选择了候选之外的任务。")
    kind = str(payload.get("kind") or "")
    if kind not in KIND_LABELS:
        raise TeamJudgeError("LLM 返回了未知证据类型。")
    claim = " ".join(str(payload.get("claim") or "").split())[:160]
    if len(claim) < 4:
        raise TeamJudgeError("LLM 返回的事实过短。")
    relevance = _number(payload, "relevance", default=0.5)
    evidence = _number(payload, "evidence_strength", default=0.5)
    intent = _number(payload, "intent_strength", default=0.5)
    goal_fit = _number(payload, "goal_fit", default=0.5)
    confidence = _number(payload, "confidence", default=0.5)
    progress = _number(
        payload,
        "progress_delta",
        default=0.0,
        high=0.35,
    )
    if kind == "delivered":
        progress = min(progress, 0.35)
    elif kind == "decision":
        progress = min(progress, 0.18)
    elif kind == "commitment":
        progress = min(progress, 0.10)
    else:
        progress = 0.0

    return (
        AlignmentDecision(
            task_id=task_id,
            kind=kind,
            kind_label=KIND_LABELS[kind],
            claim=claim,
            relevance=round(relevance, 3),
            evidence_strength=round(evidence, 3),
            intent_strength=round(intent, 3),
            goal_fit=round(goal_fit, 3),
            confidence=round(confidence, 3),
            progress_delta=round(progress, 3),
            matched_keywords=(),
            reason=" ".join(str(payload.get("reason") or "").split())[:300],
        ),
        payload,
    )

