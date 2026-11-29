"""Offline evaluation cases for team task retrieval and evidence judging."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .team_alignment import judge_message
@dataclass(frozen=True, slots=True)
class TeamEvalCase:
    text: str
    expected_task: str
    expected_kind: str


TEAM_EVAL_CASES: tuple[TeamEvalCase, ...] = (
    TeamEvalCase("标题别写学校管理系统，直接说小队作战台。", "t_position", "decision"),
    TeamEvalCase("首屏验收只看目标、进度和卡点三件事。", "t_position", "decision"),
    TeamEvalCase("这版定位还是像校园后台，不像小队作战台。", "t_position", "blocker"),
    TeamEvalCase("路演要在 8 分钟内讲清信息差闭环。", "t_pitch", "decision"),
    TeamEvalCase("产品定位已经统一为小队作战台。", "t_position", "delivered"),
    TeamEvalCase("验收口径改成评委不提示也能复述流程。", "t_position", "decision"),
    TeamEvalCase("房间同步已经跑通，连续切 3 个房间没有白屏。", "t_demo", "delivered"),
    TeamEvalCase("断线重连还有 3 秒空窗。", "t_demo", "blocker"),
    TeamEvalCase("登录和任务详情已经串成一条演示路径。", "t_demo", "delivered"),
    TeamEvalCase("任务详情接口字段冻结为 claim、evidence、owner 四层。", "t_demo", "decision"),
    TeamEvalCase("重连压到 1.2 秒了，但还没进 1 秒。", "t_demo", "blocker"),
    TeamEvalCase("演示路径可以连续走完 8 分钟。", "t_demo", "delivered"),
    TeamEvalCase("证据抽屉接口还需要你补 valid_to 字段。", "t_demo", "dependency"),
    TeamEvalCase("旧四层接口契约今天 18:00 起作废。", "t_demo", "decision"),
    TeamEvalCase("主视觉用深墨绿，不做满屏渐变。", "t_visual", "decision"),
    TeamEvalCase("任务详情改成结论在上、证据在下。", "t_visual", "decision"),
    TeamEvalCase("首页和任务详情两屏已经排完。", "t_visual", "delivered"),
    TeamEvalCase("375px 下进度环和证据按钮会挤。", "t_visual", "blocker"),
    TeamEvalCase("移动端进度环改成横向进度条。", "t_visual", "decision"),
    TeamEvalCase("证据按钮改成图标，文案放进抽屉。", "t_visual", "decision"),
    TeamEvalCase("今晚补移动端适配。", "t_visual", "commitment"),
    TeamEvalCase("试点班确定 24 人，周二下午能来。", "t_pilot", "delivered"),
    TeamEvalCase("指标砍到 4 个：组队完成率、任务响应、信息时差、周活跃。", "t_pilot", "decision"),
    TeamEvalCase("真实班级数据接入会增加一天账号隔离工作。", "t_pilot", "blocker"),
    TeamEvalCase("班长同意做对照组了。", "t_pilot", "delivered"),
    TeamEvalCase("埋点说明还没给我，约老师要等这个。", "t_pilot", "dependency"),
    TeamEvalCase("下周可以开始收集第一轮试点数据。", "t_pilot", "commitment"),
    TeamEvalCase("试点数据要脱敏，不能带学生姓名。", "t_pilot", "decision"),
    TeamEvalCase("路演故事线 v2 已经发给群。", "t_pitch", "delivered"),
    TeamEvalCase("周四晚上 9 点第一次全员彩排。", "t_pitch", "commitment"),
    TeamEvalCase("评委问答准备了 6 个点。", "t_pitch", "delivered"),
    TeamEvalCase("主讲稿还差最后两页。", "t_pitch", "blocker"),
    TeamEvalCase("路演故事线按发现信息差到决策同步来写。", "t_pitch", "decision"),
    TeamEvalCase("彩排推迟到周五晚上。", "t_pitch", "decision"),
    TeamEvalCase("评委可能追问隐私授权，提前准备一页说明。", "t_pitch", "dependency"),
    TeamEvalCase("开场不要讲学校管理系统，先讲信息差。", "t_pitch", "decision"),
)


def _ratio(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


def run_team_evaluation(
    store: Any,
    *,
    limit: int = 3,
) -> dict[str, Any]:
    tasks = store.list_tasks()
    project = store.get_project() or {}
    objective = str(project.get("objective") or "")
    task_map = {str(task["id"]): task for task in tasks}
    top1 = 0
    recall = 0
    kind_correct = 0
    joint_correct = 0
    positive_total = 0
    positive_correct = 0
    failures: list[dict[str, Any]] = []
    per_task: dict[str, dict[str, int]] = {
        task_id: {"total": 0, "top1": 0, "kind": 0}
        for task_id in task_map
    }

    for case in TEAM_EVAL_CASES:
        candidates, provider = store.retrieve_candidates_for_message(case.text)
        candidate_ids = [item.task_id for item in candidates[:limit]]
        candidate_tasks = [
            task_map[task_id]
            for task_id in candidate_ids
            if task_id in task_map
        ]
        if not candidate_tasks:
            candidate_tasks = tasks
        decision = judge_message(
            case.text,
            tasks=candidate_tasks,
            objective=objective,
        )
        rank_one = candidate_ids[:1] == [case.expected_task]
        in_recall = case.expected_task in candidate_ids
        kind_ok = decision.kind == case.expected_kind
        joint_ok = rank_one and kind_ok
        top1 += int(rank_one)
        recall += int(in_recall)
        kind_correct += int(kind_ok)
        joint_correct += int(joint_ok)
        expected_positive = case.expected_kind in {
            "delivered",
            "decision",
            "commitment",
        }
        if expected_positive:
            positive_total += 1
            positive_correct += int(decision.progress_delta > 0)
        stats = per_task.setdefault(
            case.expected_task,
            {"total": 0, "top1": 0, "kind": 0},
        )
        stats["total"] += 1
        stats["top1"] += int(rank_one)
        stats["kind"] += int(kind_ok)
        if not (joint_ok and (not expected_positive or decision.progress_delta > 0)):
            failures.append(
                {
                    "text": case.text,
                    "expected_task": task_map.get(
                        case.expected_task, {}
                    ).get("title", case.expected_task),
                    "predicted_task": task_map.get(
                        decision.task_id, {}
                    ).get("title", decision.task_id),
                    "expected_kind": case.expected_kind,
                    "predicted_kind": decision.kind,
                    "candidate_ids": candidate_ids,
                    "retrieval_score": round(
                        next(
                            (
                                item.score
                                for item in candidates
                                if item.task_id == decision.task_id
                            ),
                            0.0,
                        )
                        * 100
                    ),
                    "reason": decision.reason,
                }
            )

    total = len(TEAM_EVAL_CASES)
    output_per_task = []
    for task_id, values in per_task.items():
        if not values["total"]:
            continue
        output_per_task.append(
            {
                "task_id": task_id,
                "title": task_map[task_id]["title"],
                "total": values["total"],
                "top1_percent": round(
                    values["top1"] / values["total"] * 100
                ),
                "kind_percent": round(
                    values["kind"] / values["total"] * 100
                ),
            }
        )

    top1_rate = _ratio(top1, total)
    recall_rate = _ratio(recall, total)
    kind_rate = _ratio(kind_correct, total)
    overall = round((top1_rate + recall_rate + kind_rate) / 3, 4)
    return {
        "provider": provider,
        "sample_count": total,
        "limit": limit,
        "top1_percent": round(top1_rate * 100),
        "recall_percent": round(recall_rate * 100),
        "kind_percent": round(kind_rate * 100),
        "joint_percent": round(_ratio(joint_correct, total) * 100),
        "positive_progress_percent": round(
            _ratio(positive_correct, positive_total) * 100
        ),
        "overall_percent": round(overall * 100),
        "per_task": output_per_task,
        "failures": failures[:16],
    }

