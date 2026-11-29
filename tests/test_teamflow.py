import tempfile
import unittest
from pathlib import Path

from tongpin.teamflow import TeamFlowStore


class TeamFlowStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.store = TeamFlowStore(
            Path(self.temp_dir.name) / "teamflow.sqlite3"
        )

    def test_seeded_project_has_weighted_tasks_and_info_gaps(self) -> None:
        summary = self.store.project_summary()

        self.assertEqual(5, len(summary["tasks"]))
        self.assertGreater(summary["overall_percent"], 0)
        self.assertGreaterEqual(summary["planned_percent"], 0)
        self.assertEqual(2, len(summary["pending"]))
        self.assertEqual(2, len(summary["gaps"]))
        self.assertEqual(1, summary["stats"]["version_chain_count"])
        self.assertEqual(
            round(sum(task["weight"] for task in summary["tasks"]), 4),
            1.0,
        )

    def test_ingested_message_is_pending_until_confirmed(self) -> None:
        before = self.store.project_summary()["overall_percent"]
        candidate = self.store.ingest_message(
            thread_id="th_lead_tech",
            sender_id="m_tech",
            raw_text=(
                "任务详情接口已经完成，证据抽屉可以连续演示，"
                "断线重连也压到了 1 秒内。"
            ),
        )
        after_ingest = self.store.project_summary()["overall_percent"]

        self.assertEqual(before, after_ingest)
        self.assertEqual(
            3,
            len(self.store.list_pending()),
        )
        updated = self.store.review_extraction(
            candidate["id"],
            decision="accepted",
            reviewer="测试队长",
        )
        self.assertEqual("accepted", updated["status"])
        self.assertGreater(
            self.store.project_summary()["overall_percent"],
            after_ingest,
        )

    def test_export_contains_raw_messages_and_scoring_contract(self) -> None:
        payload = self.store.export_payload()

        self.assertEqual("teamflow-evidence-v3", payload["schema"])
        self.assertIn("messages", payload)
        self.assertIn("extractions", payload)
        self.assertIn("delivery_receipts", payload)
        self.assertIn("scoring", payload)
        self.assertTrue(
            any(
                "房间同步" in message["raw_text"]
                for message in payload["messages"]
            )
        )

    def test_sync_removes_resolved_info_gap(self) -> None:
        gap = self.store.list_info_gaps()[0]

        self.assertTrue(self.store.mark_synced(gap["id"]))
        delivered_ids = {
            item["id"] for item in self.store.list_info_gaps()
        }
        self.assertIn(gap["id"], delivered_ids)
        delivered_gap = next(
            item
            for item in self.store.list_info_gaps()
            if item["id"] == gap["id"]
        )
        self.assertEqual("待确认", delivered_gap["sync_state"])
        self.assertTrue(self.store.acknowledge_sync(gap["id"]))
        remaining_ids = {
            item["id"] for item in self.store.list_info_gaps()
        }
        self.assertNotIn(gap["id"], remaining_ids)
        receipts = self.store.export_payload()["delivery_receipts"]
        self.assertTrue(
            any(
                item["extraction_id"] == gap["id"]
                and item["acknowledged_at"]
                for item in receipts
            )
        )

    def test_fact_version_chain_keeps_superseded_fact_as_history(self) -> None:
        task = self.store.get_task("t_demo")

        self.assertEqual(1, len(task["version_chains"]))
        states = {
            item["id"]: item["version_state"]
            for item in task["evidence"]
            if item["id"] in {"ext_12", "ext_16"}
        }
        self.assertEqual("已被替代", states["ext_12"])
        self.assertEqual("当前有效", states["ext_16"])
        self.assertEqual(1, len(task["historical_facts"]))

    def test_planned_and_earned_progress_are_reported_separately(self) -> None:
        summary = self.store.project_summary()
        task = self.store.get_task("t_demo")

        self.assertEqual(
            summary["overall_percent"] - summary["planned_percent"],
            summary["deviation_percent"],
        )
        self.assertEqual(
            task["progress_percent"] - task["planned_percent"],
            task["deviation_percent"],
        )


if __name__ == "__main__":
    unittest.main()


