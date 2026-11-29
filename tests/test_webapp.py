import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from tongpin.config import Settings
from tongpin.webapp import create_app


class WebAppTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        settings = Settings(data_dir=Path(self.temp_dir.name))
        self.app = create_app(settings)
        self.client = TestClient(self.app)

    def test_dashboard_and_version_chain_render(self) -> None:
        dashboard = self.client.get("/team")
        detail = self.client.get("/team/tasks/t_demo")

        self.assertEqual(200, dashboard.status_code)
        self.assertIn("时间差雷达", dashboard.text)
        self.assertIn("事实版本链", detail.text)

    def test_message_ingestion_creates_review_candidate(self) -> None:
        response = self.client.post(
            "/team/messages",
            data={
                "thread_id": "th_lead_tech",
                "sender_id": "m_tech",
                "raw_text": "房间同步已经跑通，连续切换 3 个房间没有白屏。",
            },
            follow_redirects=True,
        )

        self.assertIn("已抽取候选", response.text)
        self.assertIn("确认计入进度", response.text)

    def test_evaluation_and_export(self) -> None:
        evaluation = self.client.get("/team/evaluation")
        exported = self.client.get("/team/export.json")

        self.assertIn("任务 Top-1", evaluation.text)
        payload = json.loads(exported.text)
        self.assertEqual("teamflow-evidence-v3", payload["schema"])

    def test_settings_update_project_and_add_member(self) -> None:
        page = self.client.get("/team/settings")
        self.assertEqual(200, page.status_code)
        self.assertIn("项目目标与验收口径", page.text)

        updated = self.client.post(
            "/team/settings/project",
            data={
                "title": "公开版测试小队",
                "objective": "完成设置页闭环。",
                "success_criteria": "保存后首页同步更新。",
                "due_at": "2026-12-30T18:00",
            },
            follow_redirects=True,
        )
        self.assertIn("项目目标已更新", updated.text)
        member = self.client.post(
            "/team/settings/members",
            data={"name": "新成员", "role_label": "研究"},
            follow_redirects=True,
        )
        self.assertIn("已添加成员", member.text)
        self.assertTrue(
            any(
                item["name"] == "新成员"
                for item in self.app.state.store.list_members()
            )
        )


if __name__ == "__main__":
    unittest.main()

