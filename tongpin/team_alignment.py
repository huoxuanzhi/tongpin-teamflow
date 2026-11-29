"""Goal-fit judging for small-team conversation evidence.

The rule-based implementation is the deterministic fallback used when no
model is available. It mirrors the structured output expected from an LLM:
task selection, intent, evidence strength, goal fit, and a proposed progress
delta. A proposed delta is never applied until a human confirms it.
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from typing import Any, Iterable


KIND_LABELS = {
    "delivered": "交付证据",
    "decision": "关键决定",
    "commitment": "行动承诺",
    "blocker": "阻塞风险",
    "dependency": "外部依赖",
    "discussion": "背景讨论",
}

INTENT_STRENGTH = {
    "delivered": 0.96,
    "decision": 0.9,
    "blocker": 0.86,
    "dependency": 0.78,
    "commitment": 0.68,
    "discussion": 0.34,
}

_BLOCKER_WORDS = (
    "卡住",
    "阻塞",
    "失败",
    "空窗",
    "风险",
    "露馅",
    "来不及",
    "未通过",
    "还差",
    "崩溃",
    "报错",
    "延期",
    "没进",
    "未进",
    "还没进",
    "不像",
    "会挤",
    "增加一天",
)
_DEPENDENCY_WORDS = (
    "依赖",
    "等待",
    "等确认",
    "需要你",
    "需要提供",
    "缺一页",
    "缺个",
    "给完",
    "对齐后",
    "还没给我",
    "需要补",
    "等这个",
    "追问",
)
_DELIVERED_WORDS = (
    "跑通",
    "已发",
    "修好",
    "上线",
    "能接",
    "可演示",
    "交付",
    "排完",
)
_DECISION_WORDS = (
    "决定",
    "定为",
    "定了",
    "改成",
    "只保留",
    "砍到",
    "拿掉",
    "不要",
    "按这个",
    "统一",
    "不改了",
    "别写",
    "直接说",
    "只看",
    "改成",
    "作废",
    "冻结",
    "只保留",
    "要脱敏",
    "不能带",
    "推迟到",
    "主视觉用",
    "提前准备",
    "按",
    "要在",
)
_COMMITMENT_WORDS = (
    "我来",
    "明早",
    "明晚",
    "今晚",
    "明天",
    "周四",
    "周二",
    "预计",
    "会完成",
    "下周",
    "补",
)
_CONCRETE_WORDS = (
    "接口",
    "字段",
    "页面",
    "脚本",
    "原型",
    "名单",
    "数据",
    "版本",
    "文档",
    "指标",
    "埋点",
    "状态机",
    "移动端",
)


def _normalize(text: str) -> str:
    normalized = str(text or "").casefold()
    return re.sub(r"[^\w\u4e00-\u9fff]+", "", normalized).replace("_", "")


def _bigrams(text: str) -> set[str]:
    compact = _normalize(text)
    if len(compact) < 2:
        return {compact} if compact else set()
    return {compact[index : index + 2] for index in range(len(compact) - 1)}


def _overlap(left: str, right: str) -> float:
    left_units = _bigrams(left)
    right_units = _bigrams(right)
    if not left_units or not right_units:
        return 0.0
    return len(left_units & right_units) / math.sqrt(
        len(left_units) * len(right_units)
    )


def _hits(text: str, words: Iterable[str]) -> int:
    normalized = str(text or "").casefold()
    return sum(1 for word in words if word in normalized)


def classify_intent(text: str) -> str:
    """Classify the strongest action implied by a message."""

    raw = str(text or "").casefold()
    if _hits(text, _BLOCKER_WORDS):
        return "blocker"
    if _hits(text, _DEPENDENCY_WORDS):
        return "dependency"
    if re.search(
        r"(已经|已)(跑通|完成|串成|排完|发|统一为|准备|确定)",
        raw,
    ) or re.search(
        r"(确定.{0,10}(人|参与|安排)|同意.{0,8}(对照|参与)|可以连续|能来)",
        raw,
    ):
        return "delivered"
    if re.search(r"(准备|备好)了?.{0,8}(个|份|页)", raw):
        return "delivered"
    if _hits(text, _DELIVERED_WORDS):
        return "delivered"
    if _hits(text, _DECISION_WORDS):
        return "decision"
    if _hits(text, _COMMITMENT_WORDS):
        return "commitment"
    return "discussion"


def _claim_excerpt(text: str, limit: int = 96) -> str:
    clean = " ".join(str(text or "").split())
    if len(clean) <= limit:
        return clean
    cut = max(clean.rfind(mark, 0, limit + 1) for mark in "。！？；")
    if cut >= 20:
        return clean[: cut + 1]
    return clean[:limit].rstrip("，,、；;。") + "…"


def _evidence_strength(text: str, intent: str) -> float:
    score = 0.28
    if re.search(r"\d", text):
        score += 0.18
    score += min(0.22, _hits(text, _CONCRETE_WORDS) * 0.055)
    score += min(0.16, _hits(text, _DELIVERED_WORDS) * 0.04)
    if len("".join(str(text).split())) >= 32:
        score += 0.08
    score += {
        "delivered": 0.1,
        "decision": 0.08,
        "blocker": 0.06,
        "dependency": 0.04,
        "commitment": 0.03,
        "discussion": 0.0,
    }[intent]
    return round(min(0.99, score), 3)


def _task_relevance(
    text: str,
    task: dict[str, Any],
    objective: str,
) -> tuple[float, list[str]]:
    keywords = [
        str(item).strip()
        for item in task.get("keywords", [])
        if str(item).strip()
    ]
    matched = [word for word in keywords if word.casefold() in text.casefold()]
    keyword_score = min(1.0, len(matched) / max(2, min(5, len(keywords))))
    text_score = _overlap(
        text,
        " ".join(
            [
                str(task.get("title") or ""),
                str(task.get("definition_of_done") or ""),
                " ".join(keywords),
            ]
        ),
    )
    objective_score = _overlap(text, objective)
    score = 0.56 * keyword_score + 0.29 * text_score + 0.15 * objective_score
    return round(min(1.0, score), 3), matched


@dataclass(frozen=True, slots=True)
class AlignmentDecision:
    task_id: str
    kind: str
    kind_label: str
    claim: str
    relevance: float
    evidence_strength: float
    intent_strength: float
    goal_fit: float
    confidence: float
    progress_delta: float
    matched_keywords: tuple[str, ...]
    reason: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def judge_message(
    text: str,
    *,
    tasks: list[dict[str, Any]],
    objective: str,
) -> AlignmentDecision:
    """Score one message against the objective and choose its best task."""

    clean = " ".join(str(text or "").split())
    if len(clean) < 6:
        raise ValueError("消息太短，至少需要 6 个字符才能判断目标关联。")
    if not tasks:
        raise ValueError("项目还没有可归属的任务。")

    kind = classify_intent(clean)
    evidence = _evidence_strength(clean, kind)
    intent = INTENT_STRENGTH[kind]
    candidates: list[tuple[float, dict[str, Any], float, list[str]]] = []
    for task in tasks:
        relevance, matched = _task_relevance(clean, task, objective)
        goal_fit = (
            0.56 * relevance
            + 0.18 * intent
            + 0.16 * evidence
            + 0.10 * _overlap(clean, objective)
        )
        candidates.append((round(goal_fit, 3), task, relevance, matched))
    goal_fit, task, relevance, matched = max(
        candidates,
        key=lambda item: (item[0], float(item[1].get("weight") or 0)),
    )

    if kind == "delivered":
        delta = 0.08 + 0.22 * goal_fit
    elif kind == "decision":
        delta = 0.03 + 0.11 * goal_fit
    elif kind == "commitment":
        delta = 0.02 + 0.05 * goal_fit
    else:
        delta = 0.0
    confidence = min(
        0.99,
        0.5 * goal_fit + 0.22 * evidence + 0.18 * intent + 0.1 * relevance,
    )
    reason = (
        f"与“{task['title']}”命中 {len(matched)} 个目标词；"
        f"{KIND_LABELS[kind]}的意图强度 {intent:.0%}，"
        f"证据强度 {evidence:.0%}。"
    )
    return AlignmentDecision(
        task_id=str(task["id"]),
        kind=kind,
        kind_label=KIND_LABELS[kind],
        claim=_claim_excerpt(clean),
        relevance=round(relevance, 3),
        evidence_strength=round(evidence, 3),
        intent_strength=round(intent, 3),
        goal_fit=round(goal_fit, 3),
        confidence=round(confidence, 3),
        progress_delta=round(delta, 3),
        matched_keywords=tuple(matched),
        reason=reason,
    )


def weighted_progress(tasks: list[dict[str, Any]]) -> float:
    """Project progress = sum(task weight * confirmed task progress)."""

    total_weight = sum(max(0.0, float(task.get("weight") or 0)) for task in tasks)
    if not total_weight:
        return 0.0
    contribution = sum(
        max(0.0, float(task.get("weight") or 0))
        * min(1.0, max(0.0, float(task.get("progress") or 0)))
        for task in tasks
    )
    return round(contribution / total_weight, 4)

