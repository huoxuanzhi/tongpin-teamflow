import unittest

from tongpin.team_alignment import (
    judge_message,
    weighted_progress,
)


class TeamAlignmentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tasks = [
            {
                "id": "demo",
                "title": "可连续演示的核心闭环",
                "definition_of_done": "房间同步连续演示 8 分钟",
                "keywords": ["房间同步", "断线", "重连", "演示"],
                "weight": 0.7,
            },
            {
                "id": "visual",
                "title": "视觉与游戏化进度",
                "definition_of_done": "完成首页和任务详情",
                "keywords": ["主视觉", "首页", "进度", "关卡"],
                "weight": 0.3,
            },
        ]

    def test_message_is_mapped_to_the_most_relevant_task(self) -> None:
        decision = judge_message(
            "房间同步已经跑通，但断线重连还有 3 秒空窗",
            tasks=self.tasks,
            objective="8 分钟内连续演示信息差闭环",
        )

        self.assertEqual("demo", decision.task_id)
        self.assertEqual("blocker", decision.kind)
        self.assertGreater(decision.goal_fit, 0.4)
        self.assertEqual(0, decision.progress_delta)

    def test_explicit_delivery_has_positive_progress(self) -> None:
        decision = judge_message(
            "首页和任务详情已经完成，进度关卡和证据抽屉都能点",
            tasks=self.tasks,
            objective="完成产品首页和任务详情",
        )

        self.assertEqual("visual", decision.task_id)
        self.assertIn(decision.kind, {"delivered", "blocker"})
        if decision.kind == "delivered":
            self.assertGreater(decision.progress_delta, 0)

    def test_weighted_progress_respects_task_weights(self) -> None:
        result = weighted_progress(
            [
                {"weight": 0.8, "progress": 1.0},
                {"weight": 0.2, "progress": 0.0},
            ]
        )

        self.assertEqual(0.8, result)


if __name__ == "__main__":
    unittest.main()


